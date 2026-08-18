"""Return & risk attribution against the structural factor risk model.

Decomposes a book's *realised* P&L into per-factor and specific contributions,
and its *ex-ante* variance into per-factor and specific shares, using the
exposures / factor returns / specific returns of a
:class:`~quantlib.riskmodel.FactorRiskModel`.

The realised decomposition is **exact by construction**: the risk model fits
``r_t = B_{t-1} f_t + ε_t`` each day, so for any weight vector ``w`` held from
``t-1`` into ``t``,

    w·r_t  =  w·(B_{t-1} f_t)  +  w·ε_t  =  (w'B_{t-1})·f_t  +  w·ε_t
           =  Σ_k x_k f_{t,k}          +  Σ_i w_i ε_{t,i}
              └ factor P&L ┘              └ specific P&L ┘

where ``x = w'B`` is the book's factor exposure.  Reconciliation therefore
closes to ~0 up to names the daily cross-sectional regression did not cover
(reported as a residual).

`signal_attribution` handles the multi-signal book: when weights are *linear*
in standardised signals (``w = Σ_s a_s z_s``), book return splits additively
into per-signal sleeves ``w⁽ˢ⁾·r`` — no cross terms.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# ----------------------------------------------------------------------------
# Book construction helper (linear, dollar-neutral, unit-gross)
# ----------------------------------------------------------------------------
def linear_book(score: pd.DataFrame, gross: float = 1.0) -> pd.DataFrame:
    """Dollar-neutral, unit-gross weights linear in a cross-sectional score.

    ``w_t ∝ score_t − mean_t(score)``, scaled so ``Σ_i |w_{t,i}| = gross``.
    Linearity makes both the factor and the per-signal decompositions exact.
    """
    s = score.sub(score.mean(axis=1), axis=0)
    gross_sum = s.abs().sum(axis=1).replace(0.0, np.nan)
    return s.div(gross_sum, axis=0).mul(gross).fillna(0.0)


def additive_sleeves(signal_z: dict, weights: pd.Series,
                     gross: float = 1.0) -> tuple[dict, pd.DataFrame]:
    """Split a linear composite book into exactly additive per-signal sleeves.

    Given standardised signals ``z_s`` and blend weights ``a_s``, the combined
    book ``linear_book(Σ a_s z_s)`` decomposes as ``Σ_s sleeve_s`` where
    ``sleeve_s = a_s (z_s − mean z_s) / N`` and ``N`` is the shared gross
    normaliser.  Because the normaliser is shared, ``sum(sleeves) == book``
    exactly, so per-signal return/risk contributions are additive.
    Returns ``(sleeves_dict, combined_book)``.
    """
    signals = list(signal_z)
    demeaned = {s: signal_z[s].sub(signal_z[s].mean(axis=1), axis=0) for s in signals}
    comp = sum(weights[s] * demeaned[s] for s in signals)
    norm = comp.abs().sum(axis=1).replace(0.0, np.nan)
    sleeves = {s: (weights[s] * demeaned[s]).div(norm, axis=0).mul(gross).fillna(0.0)
               for s in signals}
    combined = comp.div(norm, axis=0).mul(gross).fillna(0.0)
    return sleeves, combined


# ----------------------------------------------------------------------------
# Realised return attribution: factor vs specific
# ----------------------------------------------------------------------------
def factor_attribution(weights_ts: pd.DataFrame, riskmodel, *,
                       progress: bool = True) -> dict:
    """Attribute a book's realised daily P&L to factors and specific returns.

    ``weights_ts`` : date × name weights, held from each date into the next day.
    ``riskmodel``  : a *built* FactorRiskModel (exposures_, factor_returns_,
                     specific_returns_, log_ret).

    Returns a dict with ``factor_pnl`` (date × factor), ``specific_pnl``,
    ``total_pnl`` (book return over covered names), ``residual`` (reconciliation,
    ~0), ``uncovered_pnl`` (book return on names outside that day's regression),
    ``book_pnl`` (full book return), and ``exposures`` (date × factor book
    exposures) — all indexed by the return date.

    The decomposition is computed on the *covered* names — those in the day's
    cross-sectional regression, where ``r = B·f + ε`` holds by construction — so
    ``total_pnl = factor_pnl + specific_pnl`` to machine precision.  Book weight
    on uncovered names is reported separately rather than smeared into factors.
    """
    from tqdm import tqdm

    fr = riskmodel.factor_returns_
    sr = riskmodel.specific_returns_
    simple = np.expm1(riskmodel.log_ret)
    factors = list(fr.columns)

    w_dates = weights_ts.index
    ret_dates = [d for d in fr.index if d in simple.index]

    fac_rows, spec_rows, tot_rows, exp_rows, unc_rows, book_rows = {}, {}, {}, {}, {}, {}
    it = tqdm(ret_dates, desc="factor attribution", disable=not progress)
    for tau in it:
        # weights held into day tau were set on the prior weight date < tau
        prior = w_dates[w_dates < tau]
        if len(prior) == 0:
            continue
        w = weights_ts.loc[prior[-1]]
        w = w[w != 0.0]
        if w.empty:
            continue
        B = riskmodel.exposures_.matrix(prior[-1])    # the B used in the tau regression
        eps = sr.loc[tau].dropna()                    # covered names = regression names
        r = simple.loc[tau]

        covered = w.index.intersection(eps.index).intersection(B.index)
        if len(covered) == 0:
            continue
        wv = w.loc[covered].to_numpy()
        x = wv @ B.loc[covered, factors].fillna(0.0).to_numpy()          # book exposure
        fac_pnl = x * fr.loc[tau].reindex(factors).fillna(0.0).to_numpy()  # per-factor P&L
        spec_pnl = float((w.loc[covered] * eps.loc[covered]).sum())
        total_cov = float((w.loc[covered] * r.reindex(covered).fillna(0.0)).sum())

        book_names = w.index.intersection(r.dropna().index)
        book_pnl = float((w.loc[book_names] * r.loc[book_names]).sum())

        fac_rows[tau] = pd.Series(fac_pnl, index=factors)
        spec_rows[tau] = spec_pnl
        tot_rows[tau] = total_cov
        book_rows[tau] = book_pnl
        unc_rows[tau] = book_pnl - total_cov
        exp_rows[tau] = pd.Series(x, index=factors)

    factor_pnl = pd.DataFrame(fac_rows).T.reindex(columns=factors)
    specific_pnl = pd.Series(spec_rows, name="specific")
    total_pnl = pd.Series(tot_rows, name="total")
    residual = (total_pnl - factor_pnl.sum(axis=1) - specific_pnl).rename("residual")
    exposures = pd.DataFrame(exp_rows).T.reindex(columns=factors)
    return {"factor_pnl": factor_pnl.sort_index(),
            "specific_pnl": specific_pnl.sort_index(),
            "total_pnl": total_pnl.sort_index(),
            "residual": residual.sort_index(),
            "uncovered_pnl": pd.Series(unc_rows, name="uncovered").sort_index(),
            "book_pnl": pd.Series(book_rows, name="book").sort_index(),
            "exposures": exposures.sort_index()}


def attribution_summary(attr: dict, style_factors=None,
                        trading_days: int = 252) -> pd.DataFrame:
    """Annualised P&L and share of total by factor group + specific + residual."""
    fp, sp, tp = attr["factor_pnl"], attr["specific_pnl"], attr["total_pnl"]
    total_ann = tp.mean() * trading_days
    rows = {}
    for f in fp.columns:
        rows[f] = fp[f].mean() * trading_days
    rows["specific"] = sp.mean() * trading_days
    rows["residual"] = attr["residual"].mean() * trading_days
    s = pd.Series(rows, name="ann_pnl")
    out = s.to_frame()
    out["pct_of_total"] = 100 * s / total_ann if total_ann != 0 else np.nan
    if style_factors is not None:
        grp = {f: ("style" if f in style_factors else "industry")
               for f in fp.columns}
        grp.update({"specific": "specific", "residual": "residual"})
        out["group"] = pd.Series(grp)
    return out


# ----------------------------------------------------------------------------
# Ex-ante risk attribution: factor vs specific share of variance
# ----------------------------------------------------------------------------
def risk_attribution(weights_ts: pd.DataFrame, riskmodel, *,
                     asofs=None, progress: bool = True) -> dict:
    """% of ex-ante variance from each factor vs specific, over time.

    var = w'Σw = x'Fx + w'Δw, with x = w'B.  The factor block x'Fx is split by
    ``contribution_k = x_k (F x)_k`` (sums to x'Fx exactly).
    """
    from tqdm import tqdm

    factors = list(riskmodel.factor_returns_.columns)
    w_dates = weights_ts.index
    if asofs is None:
        asofs = w_dates[::21]                       # monthly by default
    rows = {}
    it = tqdm(asofs, desc="risk attribution", disable=not progress)
    for asof in it:
        prior = w_dates[w_dates <= asof]
        if len(prior) == 0:
            continue
        w = weights_ts.loc[prior[-1]]
        w = w[w != 0.0]
        B = riskmodel.exposures_.matrix(asof)
        F = riskmodel.factor_cov(asof)
        spec = riskmodel.specific_var(asof)
        names = w.index.intersection(B.index).intersection(spec.index)
        if len(names) < 5:
            continue
        wv = w.loc[names].to_numpy()
        Bm = B.loc[names, F.columns].fillna(0.0).to_numpy()
        x = wv @ Bm
        Fx = F.to_numpy() @ x
        fac_contrib = x * Fx                        # per-factor variance contribution
        spec_contrib = float((wv ** 2 * spec.loc[names].to_numpy()).sum())
        total = float(fac_contrib.sum() + spec_contrib)
        if total <= 0:
            continue
        row = dict(zip(F.columns, fac_contrib))
        row["specific"] = spec_contrib
        rows[asof] = pd.Series(row) / total * 100.0
    pct = pd.DataFrame(rows).T
    pct = pct.reindex(columns=factors + ["specific"]).sort_index()
    return {"pct_variance": pct,
            "factor_frac": pct[factors].sum(axis=1),
            "specific_frac": pct["specific"]}


# ----------------------------------------------------------------------------
# Signal (sleeve) attribution — additive for linear books
# ----------------------------------------------------------------------------
def signal_attribution(sleeve_weights: dict, riskmodel=None,
                       log_ret: pd.DataFrame = None, *,
                       cov_asof=None, trading_days: int = 252) -> pd.DataFrame:
    """Per-signal contribution to return and (optionally) risk of the combined book.

    ``sleeve_weights`` : ``{signal: DataFrame(date × name)}`` such that the
    combined book is ``Σ_s sleeve_weights[s]`` (see :func:`linear_book`).  Return
    contribution of sleeve ``s`` = mean daily ``w⁽ˢ⁾·r``, annualised (exact,
    additive).  If a risk model is supplied, also reports each sleeve's ex-ante
    risk contribution ``w⁽ˢ⁾'Σ w_total`` at ``cov_asof`` (sums to total variance).
    """
    if log_ret is None:
        log_ret = riskmodel.log_ret
    simple = np.expm1(log_ret)
    signals = list(sleeve_weights)
    combined = sum(sleeve_weights[s] for s in signals)

    # return contribution: w_t held into t+1
    rows = {}
    total = combined.shift(1).mul(simple).sum(axis=1)
    for s in signals:
        pnl = sleeve_weights[s].shift(1).mul(simple).sum(axis=1)
        rows[s] = pnl.mean() * trading_days
    ret_df = pd.Series(rows, name="ann_return_contrib").to_frame()
    ret_df["pct_of_return"] = 100 * ret_df["ann_return_contrib"] / (
        total.mean() * trading_days)

    # risk contribution at a snapshot
    if riskmodel is not None:
        asof = cov_asof if cov_asof is not None else combined.index[-1]
        riskmodel.fit(asof=asof)
        Sigma = riskmodel.cov_df(asof)
        names = Sigma.index
        w_tot = combined.loc[combined.index[combined.index <= asof][-1]].reindex(
            names).fillna(0.0).to_numpy()
        Sw = Sigma.to_numpy() @ w_tot
        risk = {}
        for s in signals:
            ws = sleeve_weights[s].loc[
                sleeve_weights[s].index[sleeve_weights[s].index <= asof][-1]
            ].reindex(names).fillna(0.0).to_numpy()
            risk[s] = float(ws @ Sw)
        tot_var = float(w_tot @ Sw)
        ret_df["pct_of_variance"] = pd.Series(
            {s: 100 * risk[s] / tot_var for s in signals}) if tot_var > 0 else np.nan
    return ret_df


__all__ = ["linear_book", "additive_sleeves", "factor_attribution",
           "attribution_summary", "risk_attribution", "signal_attribution"]
