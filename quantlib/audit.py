"""The Seven Sins of Quantitative Investing, as code that can fail.

Luo et al.'s taxonomy (Deutsche Bank, 2014) is usually consumed as a checklist —
a page in a methodology appendix asserting that the authors were careful.  A
checklist a human ticks is not a control; it passes exactly when the author
believes it should.  This module turns each sin into a **function that runs on
the actual backtest and returns a verdict**, so "we accounted for costs" becomes
a number with a threshold and the audit table can come out red.

The sins, and what each is measured by here:

===  ====================  ==========================================================
#    Sin                   Test
===  ====================  ==========================================================
1    Survivorship          Does the panel contain names that stopped trading, and in
                           what proportion?  A panel of pure survivors fails.
2    Look-ahead            Delay the signal one more day.  A signal whose edge
                           evaporates was trading on information it did not have.
3    Storytelling          Is there a registered ex-ante hypothesis, and was the
                           fingerprint logged before the result?
4    Data mining           Deflated Sharpe at the *effective* trial count, not the
                           flattering count of one.
5    Transaction costs     Does the sign of the edge survive doubling the cost model?
6    Outliers              Drop the best 1% of days.  What is left?
7    Shorting / asymmetry  Is the edge in the short leg, and is that leg actually
                           shortable at the sizes assumed?
===  ====================  ==========================================================

An eighth check, :func:`check_staleness`, covers data quality — stale quotes
manufacture zero-return days that flatter Sharpe and suppress measured turnover.
It is not one of Luo's seven, but it belongs in the same table because it fails
the same way: silently, and in the direction of a better-looking backtest.

Verdicts are ``PASS`` / ``WARN`` / ``FAIL`` / ``N/A``.  ``N/A`` is used when the
inputs to a check were not supplied — and is deliberately *not* a pass, because
"we did not test for it" and "it is fine" must never render identically.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

from . import crossval, data as qdata, engines, validation
from .metrics import annualize

PASS, WARN, FAIL, NA = "PASS", "WARN", "FAIL", "N/A"


@dataclass
class AuditCheck:
    """One executed check: what was tested, the number, and the verdict."""
    sin: str
    check: str
    verdict: str
    statistic: float = np.nan
    threshold: float = np.nan
    detail: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def audit_frame(checks) -> pd.DataFrame:
    """Tabulate checks; ``FAIL`` first so the table reads worst-first."""
    df = pd.DataFrame([c.to_dict() for c in checks])
    if df.empty:
        return df
    order = {FAIL: 0, WARN: 1, NA: 2, PASS: 3}
    return (df.assign(_o=df["verdict"].map(order))
              .sort_values(["_o", "sin"]).drop(columns="_o").reset_index(drop=True))


def verdict_counts(checks) -> dict:
    out = {FAIL: 0, WARN: 0, NA: 0, PASS: 0}
    for c in checks:
        out[c.verdict] = out.get(c.verdict, 0) + 1
    return out


# ----------------------------------------------------------------------------
# Sin 1 — survivorship
# ----------------------------------------------------------------------------
def check_survivorship(prices: pd.DataFrame, *, universe=None,
                       min_dead_frac: float = 0.10) -> AuditCheck:
    """Fraction of the panel that stops trading before the sample ends.

    A universe assembled from *today's* index members contains, by construction,
    only companies that still exist; every acquisition and every bankruptcy has
    been quietly deleted.  The tell is arithmetic: over a decade a real equity
    panel loses names continuously, so a dead-name fraction near zero is not
    good data hygiene, it is the bias itself.

    ``min_dead_frac`` is a floor on plausibility, not a target — roughly 3-5% of
    an index turns over per year, so a decade-long panel with under 10% dead
    names has almost certainly been reconstructed from a current membership list.
    """
    if prices is None or prices.empty:
        return AuditCheck("1 survivorship", "dead names in panel", NA,
                          detail="no price panel supplied")
    last = prices.index[-1]
    # a name whose last quote predates the panel end by a month has left the panel
    cutoff = last - pd.Timedelta(days=30)
    ends = prices.apply(lambda s: s.last_valid_index())
    dead = int((ends < cutoff).sum())
    n = int(prices.shape[1])
    frac = dead / n if n else np.nan
    yrs = (last - prices.index[0]).days / 365.25
    detail = (f"{dead}/{n} names stop trading before {cutoff.date()} "
              f"over {yrs:.1f}y")
    if universe is not None:
        try:
            detail += f"; {len(universe.exit_events())} index exits in membership"
        except Exception:
            pass
    if frac >= min_dead_frac:
        return AuditCheck("1 survivorship", "dead names in panel", PASS,
                          frac, min_dead_frac, detail)
    if dead > 0:
        return AuditCheck("1 survivorship", "dead names in panel", WARN,
                          frac, min_dead_frac,
                          detail + " — thin for the sample length")
    return AuditCheck("1 survivorship", "dead names in panel", FAIL, frac,
                      min_dead_frac, detail + " — panel is survivors only")


# ----------------------------------------------------------------------------
# Sin 2 — look-ahead
# ----------------------------------------------------------------------------
def check_lookahead(score: pd.DataFrame, log_ret: pd.DataFrame, adv=None, *,
                    retain_min: float = 0.50, material: float = 0.05,
                    **book) -> AuditCheck:
    """Re-run the book with one extra day of lag and keep the ratio.

    This is the cheapest look-ahead detector there is and it catches the common
    cases: a signal built from the same day's close and traded at that close, a
    fundamental aligned on report date rather than filing date, a rolling window
    that is centred instead of trailing.  The mechanism is simple — if the edge
    lives entirely in information dated the same day as the trade, delaying by
    one day destroys it.

    Note the direction of inference.  A *pass* is weak evidence (an edge robust
    to lag can still be look-ahead at a longer offset); a *fail* is strong.
    Genuine short-horizon signals do decay fast, so a FAIL here means "explain
    this", not "this is fraud".
    """
    if score is None or log_ret is None:
        return AuditCheck("2 look-ahead", "lag+1 retention", NA,
                          detail="no score/returns supplied")
    a = _net_sharpe(score, log_ret, adv, **book)
    b = _net_sharpe(score.shift(1), log_ret, adv, **book)
    if not np.isfinite(a):
        return AuditCheck("2 look-ahead", "lag+1 retention", NA, np.nan,
                          retain_min, "base Sharpe not finite")
    if abs(a) < material:
        # "retained 27% of an edge of -0.011" is arithmetic, not evidence: the
        # ratio's denominator is noise, so it can read as a look-ahead warning
        # for a signal that simply has no edge to lose. A signal this flat has
        # already failed elsewhere; it must not also collect a spurious flag.
        return AuditCheck("2 look-ahead", "lag+1 retention", NA, np.nan,
                          retain_min,
                          f"base Sharpe {a:+.3f} is below the materiality "
                          f"threshold {material:g} — retention is undefined")
    ratio = b / a
    detail = f"net Sharpe {a:.3f} → {b:.3f} with one more day of lag"
    if a > 0 and ratio < 0:
        return AuditCheck("2 look-ahead", "lag+1 retention", FAIL, ratio,
                          retain_min, detail + " — sign flips")
    if ratio < retain_min:
        return AuditCheck("2 look-ahead", "lag+1 retention", WARN, ratio,
                          retain_min, detail + " — most of the edge is same-day")
    return AuditCheck("2 look-ahead", "lag+1 retention", PASS, ratio,
                      retain_min, detail)


# ----------------------------------------------------------------------------
# Sin 3 — storytelling
# ----------------------------------------------------------------------------
def check_storytelling(spec, ledger=None, *, min_chars: int = 40) -> AuditCheck:
    """A registered, pre-committed economic hypothesis — not a post-hoc one.

    Storytelling is the sin of finding the pattern first and the explanation
    second, and it is invisible in results: the paper reads identically either
    way.  The only defence is procedural, so this check is procedural — the
    hypothesis must exist, be substantive, and (if a ledger is supplied) the
    fingerprint must already be in it, meaning the signal was declared before it
    was scored.
    """
    if spec is None:
        return AuditCheck("3 storytelling", "ex-ante hypothesis", NA,
                          detail="no SignalSpec supplied")
    hyp = (getattr(spec, "economic_hypothesis", "") or "").strip()
    n = len(hyp)
    if n < min_chars:
        return AuditCheck("3 storytelling", "ex-ante hypothesis", FAIL, n,
                          min_chars, f"hypothesis is {n} chars — too thin to falsify")
    if ledger is not None:
        fp = spec.fingerprint()
        if fp not in ledger:
            return AuditCheck("3 storytelling", "ex-ante hypothesis", WARN, n,
                              min_chars,
                              "hypothesis present but fingerprint not previously "
                              "registered — cannot prove it predates the result")
    return AuditCheck("3 storytelling", "ex-ante hypothesis", PASS, n, min_chars,
                      hyp[:80] + ("…" if n > 80 else ""))


# ----------------------------------------------------------------------------
# Sin 4 — data mining
# ----------------------------------------------------------------------------
def check_data_mining(net_is: pd.Series, family: pd.DataFrame | None = None, *,
                      n_trials: int | None = None, sr_std: float = 0.0,
                      dsr_min: float = 0.95) -> AuditCheck:
    """Deflated Sharpe against the *effective* number of trials.

    Two ways of getting this wrong point in opposite directions.  Deflating by
    one trial ignores the search entirely.  Deflating by the raw count of
    configurations over-charges, because twenty variants of momentum correlated
    at 0.95 are nothing like twenty independent bets at the tails of a
    distribution.  When ``family`` is supplied the trial count is the effective
    one from :func:`quantlib.crossval.effective_n_trials`, which sits between.
    """
    r = pd.Series(net_is).dropna()
    if len(r) < 20:
        return AuditCheck("4 data mining", "DSR at effective trials", NA,
                          detail="track too short")
    stats = validation.sharpe_stats(r)
    if family is not None and family.shape[1] >= 2:
        n_eff = crossval.effective_n_trials(family, method="cluster")
        n_part = crossval.effective_n_trials(family, method="participation")
        trials = int(round(max(n_eff, 1.0)))
        srs = crossval._sharpe_cols(family.dropna(how="any").to_numpy())
        srs = srs[np.isfinite(srs)]
        sr_std = float(np.std(srs, ddof=1)) if len(srs) >= 2 else sr_std
        note = (f"{family.shape[1]} configs → {n_eff:.0f} clusters "
                f"({n_part:.1f} by participation ratio)")
    else:
        trials = int(n_trials or 1)
        note = f"{trials} trials as supplied"
    d = validation.deflated_sharpe(stats["sr"], stats["n"], trials, sr_std,
                                   skew=stats["skew"], kurt=stats["kurt"])
    dsr = float(d["dsr"])
    detail = (f"{note}; benchmark SR/period {d['selection_benchmark_sr']:.4f}, "
              f"DSR {dsr:.3f}")
    if dsr >= dsr_min:
        return AuditCheck("4 data mining", "DSR at effective trials", PASS, dsr,
                          dsr_min, detail)
    if dsr >= 0.5:
        return AuditCheck("4 data mining", "DSR at effective trials", WARN, dsr,
                          dsr_min, detail)
    return AuditCheck("4 data mining", "DSR at effective trials", FAIL, dsr,
                      dsr_min, detail + " — indistinguishable from the best of the search")


# ----------------------------------------------------------------------------
# Sin 5 — transaction costs
# ----------------------------------------------------------------------------
def check_costs(score: pd.DataFrame, log_ret: pd.DataFrame, adv=None, *,
                spread=5e-4, multiple: float = 2.0, **book) -> AuditCheck:
    """Does the edge survive doubling the cost model?

    Ignoring costs is the easy version of this sin and nobody publishes it any
    more; the live version is *assuming a cost model and never testing it*.  A
    calibrated spread is an estimate with error bars, so the question is not
    "what is net Sharpe" but "how wrong would the cost model have to be before
    the conclusion changes".  Doubling is the crude but decisive version: a
    strategy whose sign flips at 2× costs is a statement about the cost model,
    not about the market.
    """
    if score is None or log_ret is None:
        return AuditCheck("5 costs", "sign survives 2× costs", NA,
                          detail="no score/returns supplied")
    gross = _net_sharpe(score, log_ret, adv, spread=0.0, impact_bps=0.0, **book)
    base = _net_sharpe(score, log_ret, adv, spread=spread, **book)
    dbl = _net_sharpe(score, log_ret, adv,
                      spread=(spread * multiple if np.isscalar(spread)
                              else spread * multiple),
                      impact_bps=10.0 * multiple, **book)
    detail = f"gross {gross:.3f} → net {base:.3f} → {multiple:g}× costs {dbl:.3f}"
    if not np.isfinite(base):
        return AuditCheck("5 costs", "sign survives 2× costs", NA, np.nan, 0.0, detail)
    if base <= 0:
        return AuditCheck("5 costs", "sign survives 2× costs", FAIL, dbl, 0.0,
                          detail + " — unprofitable at the base cost model")
    if dbl <= 0:
        return AuditCheck("5 costs", "sign survives 2× costs", FAIL, dbl, 0.0,
                          detail + " — the result is a claim about the cost model")
    if dbl < 0.5 * base:
        return AuditCheck("5 costs", "sign survives 2× costs", WARN, dbl, 0.0,
                          detail + " — over half the edge is cost-model-dependent")
    return AuditCheck("5 costs", "sign survives 2× costs", PASS, dbl, 0.0, detail)


# ----------------------------------------------------------------------------
# Sin 6 — outliers
# ----------------------------------------------------------------------------
def check_outliers(net_daily: pd.Series, *, drop_frac: float = 0.01,
                   retain_min: float = 0.50) -> AuditCheck:
    """Sharpe after deleting the best ``drop_frac`` of days.

    A backtest whose P&L is a handful of days is not a strategy with a Sharpe
    ratio; it is a lottery ticket with a Sharpe ratio computed on it.  The
    distinction matters because those days are also the least reproducible part
    of the record — they are where the fill assumptions are most heroic, where
    the spread was widest, and where a real book would have been capacity-
    constrained.  Deleting the top 1% and asking what remains separates a
    persistent edge from a jackpot.
    """
    r = pd.Series(net_daily).dropna()
    if len(r) < 50:
        return AuditCheck("6 outliers", "Sharpe ex top 1% days", NA,
                          detail="track too short")
    base = annualize(r)["sharpe"]
    k = max(1, int(np.ceil(drop_frac * len(r))))
    trimmed = r.drop(r.nlargest(k).index)
    ex = annualize(trimmed)["sharpe"]
    top = float(r.nlargest(k).sum())
    tot = float(r.sum())
    ratio = ex / base if np.isfinite(base) and abs(base) > 1e-9 else np.nan
    # The "% of total P&L" figure is unbounded when total P&L is near zero — a
    # book that nets to nothing can report 700% and the number means only that
    # the denominator vanished. Say so rather than printing it.
    share = (f"{top / tot:.0%} of total P&L" if abs(tot) > abs(top) * 0.05
             else "total P&L is near zero, so its share is undefined")
    detail = (f"Sharpe {base:.3f} → {ex:.3f} dropping the best {k} of {len(r)} "
              f"days ({share})")
    if not np.isfinite(ratio):
        return AuditCheck("6 outliers", "Sharpe ex top 1% days", NA, ratio,
                          retain_min, detail)
    if base > 0 and ex <= 0:
        return AuditCheck("6 outliers", "Sharpe ex top 1% days", FAIL, ratio,
                          retain_min, detail + " — the edge is those days")
    if ratio < retain_min:
        return AuditCheck("6 outliers", "Sharpe ex top 1% days", WARN, ratio,
                          retain_min, detail)
    return AuditCheck("6 outliers", "Sharpe ex top 1% days", PASS, ratio,
                      retain_min, detail)


# ----------------------------------------------------------------------------
# Sin 7 — shorting & asymmetry
# ----------------------------------------------------------------------------
def check_shorting(score: pd.DataFrame, log_ret: pd.DataFrame, *,
                   quantile: float = 0.20, prices=None, adv=None,
                   min_price: float = 5.0, min_adv: float = 5e6,
                   max_short_share: float = 0.80) -> AuditCheck:
    """Split the book into its legs; check the short leg is real and tradable.

    A dollar-neutral backtest quietly assumes the short leg is executable at the
    same cost as the long leg.  It is not: locate is not free, the borrow on a
    distressed small-cap is not free or even available, and the names a
    cross-sectional signal wants to short hardest are the ones where it is worst.
    Two failure modes are separated here — the edge being *concentrated* in the
    short leg, and the short leg holding names that would be hard to borrow.
    """
    if score is None or log_ret is None:
        return AuditCheck("7 shorting", "short-leg dependence", NA,
                          detail="no score/returns supplied")
    w = engines.daily_target_weights(score, quantile)
    sret = np.expm1(log_ret[score.columns]).reindex(w.index).fillna(0.0)
    long_pnl = (w.clip(lower=0) * sret).sum(axis=1)
    short_pnl = (w.clip(upper=0) * sret).sum(axis=1)
    tl, ts = float(long_pnl.sum()), float(short_pnl.sum())
    total = tl + ts
    share = ts / total if abs(total) > 1e-12 else np.nan

    detail = (f"long leg {annualize(long_pnl)['sharpe']:.3f} / short leg "
              f"{annualize(short_pnl)['sharpe']:.3f} Sharpe; "
              f"short is {share:.0%} of gross P&L")

    # how much of the short book would be hard to borrow?
    hard = np.nan
    if prices is not None and adv is not None:
        shorts = w < 0
        bad = shorts & ((prices.reindex_like(w) < min_price) |
                        (adv.reindex_like(w) < min_adv))
        n_short = shorts.sum(axis=1).replace(0, np.nan)
        hard = float((bad.sum(axis=1) / n_short).mean())
        detail += f"; {hard:.0%} of short names below ${min_price:g}/{min_adv/1e6:.0f}M ADV"

    if np.isfinite(hard) and hard > 0.25:
        return AuditCheck("7 shorting", "short-leg dependence", FAIL, share,
                          max_short_share,
                          detail + " — a quarter of the short book is not reliably borrowable")
    if np.isfinite(share) and share > max_short_share:
        return AuditCheck("7 shorting", "short-leg dependence", WARN, share,
                          max_short_share, detail + " — edge concentrated in the short leg")
    if np.isfinite(hard) and hard > 0.10:
        return AuditCheck("7 shorting", "short-leg dependence", WARN, share,
                          max_short_share, detail)
    return AuditCheck("7 shorting", "short-leg dependence", PASS, share,
                      max_short_share, detail)


# ----------------------------------------------------------------------------
# Data quality — stale quotes
# ----------------------------------------------------------------------------
def check_staleness(prices: pd.DataFrame, *, max_repeat: int = 10,
                    max_frac: float = 0.05) -> AuditCheck:
    """Names carrying long runs of an identical price.

    A stale quote is a zero return that is not a zero return.  It flatters
    Sharpe (a day of no measured volatility), understates turnover (the signal
    does not move, so the book does not trade), and it clusters exactly where a
    backtest is most fragile: illiquid names in stressed periods.  This wraps
    :func:`quantlib.data.staleness_report`, which already existed in the platform
    and was never wired into the referee.
    """
    if prices is None or prices.empty:
        return AuditCheck("data quality", "stale price runs", NA,
                          detail="no price panel supplied")
    rep = qdata.staleness_report(prices, max_repeat=max_repeat)
    n = int(prices.shape[1])
    frac = len(rep) / n if n else np.nan
    worst = f"worst {rep.index[0]} ({int(rep.iloc[0, 0])}d)" if len(rep) else "none"
    detail = f"{len(rep)}/{n} names with a run ≥ {max_repeat}d; {worst}"
    if frac <= max_frac:
        return AuditCheck("data quality", "stale price runs", PASS, frac,
                          max_frac, detail)
    if frac <= 3 * max_frac:
        return AuditCheck("data quality", "stale price runs", WARN, frac,
                          max_frac, detail)
    return AuditCheck("data quality", "stale price runs", FAIL, frac, max_frac,
                      detail)


# ----------------------------------------------------------------------------
# The whole audit
# ----------------------------------------------------------------------------
def audit_signal(score: pd.DataFrame, log_ret: pd.DataFrame, *,
                 net_daily: pd.Series | None = None,
                 prices=None, adv=None, universe=None, spec=None, ledger=None,
                 family: pd.DataFrame | None = None, n_trials: int | None = None,
                 spread=5e-4, quantile: float = 0.20, **book) -> list[AuditCheck]:
    """Run every check and return the list.

    Nothing here is inferred from the caller's confidence: a check whose inputs
    are missing returns ``N/A``, which :func:`audit_frame` sorts above ``PASS``
    so an audit that mostly did not run cannot be mistaken for one that mostly
    passed.
    """
    book.setdefault("step", 5)
    book.setdefault("gmv", 1e7)
    if net_daily is None:
        run = engines.run_fixed(score, log_ret, _adv_or_unit(adv, score),
                                spread=spread, quantile=quantile, **book)
        net_daily = run["net_daily"]
    return [
        check_survivorship(prices, universe=universe),
        check_lookahead(score, log_ret, adv, spread=spread, quantile=quantile, **book),
        check_storytelling(spec, ledger),
        check_data_mining(net_daily, family, n_trials=n_trials),
        check_costs(score, log_ret, adv, spread=spread, quantile=quantile, **book),
        check_outliers(net_daily),
        check_shorting(score, log_ret, quantile=quantile, prices=prices, adv=adv),
        check_staleness(prices),
    ]


def _adv_or_unit(adv, score):
    if adv is not None:
        return adv
    return pd.DataFrame(1e12, index=score.index, columns=score.columns)


def _net_sharpe(score, log_ret, adv, **book) -> float:
    """Annualised net Sharpe of the standard fixed book (in-sample window as given)."""
    book.setdefault("step", 5)
    book.setdefault("gmv", 1e7)
    try:
        run = engines.run_fixed(score, log_ret, _adv_or_unit(adv, score), **book)
    except Exception:
        return np.nan
    return float(annualize(run["net_daily"])["sharpe"])


__all__ = ["AuditCheck", "audit_signal", "audit_frame", "verdict_counts",
           "check_survivorship", "check_lookahead", "check_storytelling",
           "check_data_mining", "check_costs", "check_outliers",
           "check_shorting", "check_staleness",
           "PASS", "WARN", "FAIL", "NA"]
