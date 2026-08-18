"""Published alphas, implemented from the papers rather than from folklore.

Every signal here comes from a specific published paper and is written to that
paper's construction, not to a plausible-sounding approximation of it. That
distinction is the whole point of the module: "momentum" and "12-month
cumulative return, skipping the last month, z-scored" are different objects, and
a replication that quietly substitutes the second for the first is not testing
the published result.

Implemented (all price/volume — the fundamentals-based AQR factors, QMJ and
gross profitability, need a point-in-time fundamental source this repo does not
yet have and are deliberately absent rather than approximated from current
snapshots):

``frazzini_pedersen_beta`` / ``betting_against_beta``
    Frazzini & Pedersen (2014), *Betting Against Beta*. Volatility from one year
    of daily returns, correlation from **five years of overlapping three-day**
    returns, then shrunk toward one.
``information_discreteness`` / ``fip_momentum``
    Da, Gurun & Warachka (2014), *Frog in the Pan*. Momentum delivered in many
    small steps is underreacted to more than the same momentum delivered in a
    few jumps, because continuous information attracts less attention.
``residual_momentum``
    Blitz, Huij & Martens (2011). Momentum measured on factor-model residuals
    and scaled by residual volatility — momentum with its factor bets removed,
    which is the version that survives risk adjustment.
``time_series_momentum``
    Moskowitz, Ooi & Pedersen (2012). A signal about an asset's *own* past, not
    its rank against peers, and therefore the only one here that a
    cross-sectional dollar-neutral book cannot express.

All functions return raw ``date × name`` panels. Cross-sectional standardisation
is the caller's (``quantlib.weights.cross_sectional_z``), as everywhere else in
the platform.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS_YEAR = 252


# ----------------------------------------------------------------------------
# Betting Against Beta — Frazzini & Pedersen (2014)
# ----------------------------------------------------------------------------
BAB_VOL_WINDOW = 252           # 1 year of daily returns for σ
BAB_CORR_WINDOW = 1260         # 5 years for ρ
BAB_CORR_HORIZON = 3           # overlapping 3-day returns
BAB_SHRINK = 0.6               # β = 0.6·β̂ + 0.4·1


def frazzini_pedersen_beta(log_ret: pd.DataFrame, market: pd.Series | None = None,
                           *, vol_window: int = BAB_VOL_WINDOW,
                           corr_window: int = BAB_CORR_WINDOW,
                           corr_horizon: int = BAB_CORR_HORIZON,
                           shrink: float = BAB_SHRINK,
                           min_corr_obs: int = 750) -> pd.DataFrame:
    """β estimated the way the BAB paper estimates it — which is not OLS.

    ``β̂ = ρ · σᵢ/σₘ`` with the two pieces measured on **different windows and
    different horizons**: volatility from one year of daily returns, correlation
    from five years of overlapping three-day returns. The asymmetry is not
    fussiness. Correlations move slowly and need a long window to be estimated at
    all; volatilities move fast and a long window would report last year's risk.
    The three-day horizon is there to absorb nonsynchronous trading — a
    small-cap's daily return correlates mechanically less with the market simply
    because it trades less often, and a daily-frequency beta reads that
    microstructure artefact as genuinely low risk. Since BAB *buys* low beta,
    that artefact would flow straight into the portfolio.

    The final ``0.6·β̂ + 0.4·1`` shrink toward the market is Vasicek/Elton-Gruber
    shrinkage: a cross-sectional beta estimate is noisy, and the noise is exactly
    what a rank-based long-short portfolio concentrates on.

    ``market`` defaults to the equal-weighted cross-section.
    """
    mkt = log_ret.mean(axis=1) if market is None else pd.Series(market).reindex(
        log_ret.index)

    sd_i = log_ret.rolling(vol_window, min_periods=vol_window // 2).std()
    sd_m = mkt.rolling(vol_window, min_periods=vol_window // 2).std()

    # overlapping k-day returns, then a long-window correlation with the market
    r_i = log_ret.rolling(corr_horizon).sum()
    r_m = mkt.rolling(corr_horizon).sum()
    rho = r_i.rolling(corr_window, min_periods=min_corr_obs).corr(r_m)

    beta_hat = rho.mul(sd_i.div(sd_m.replace(0, np.nan), axis=0))
    return shrink * beta_hat + (1.0 - shrink)


def betting_against_beta(log_ret: pd.DataFrame, market: pd.Series | None = None,
                         **kw) -> pd.DataFrame:
    """The BAB cross-sectional score: **negated** beta (long low, short high).

    The published BAB *portfolio* also levers the low-beta leg and de-levers the
    high-beta leg so the combination is ex-ante beta-neutral. That step is
    portfolio construction, not signal, and this repo's book builder owns it —
    so what is returned here is the ranking variable, and any beta-neutrality is
    imposed downstream. Worth stating plainly, because a large part of published
    BAB returns comes from that leverage step rather than from the ranking, and a
    dollar-neutral book will not reproduce the paper's Sharpe.
    """
    return -frazzini_pedersen_beta(log_ret, market, **kw)


# ----------------------------------------------------------------------------
# Frog in the Pan — Da, Gurun & Warachka (2014)
# ----------------------------------------------------------------------------
FIP_FORMATION, FIP_SKIP = 252, 21


def information_discreteness(log_ret: pd.DataFrame, *,
                             formation: int = FIP_FORMATION,
                             skip: int = FIP_SKIP) -> pd.DataFrame:
    """``ID = sgn(PRET) · (%neg − %pos)`` over the momentum formation window.

    Negative ID means the move arrived *continuously* — many small same-signed
    days; positive ID means it arrived in jumps. The paper's claim is that
    continuous information is underreacted to more strongly, because a sequence
    of small moves attracts less investor attention than one large one, so
    momentum among low-ID names is both larger and more persistent.

    Note the ``sgn(PRET)`` term: it makes ID comparable for winners and losers.
    A loser whose decline came in many small down-days has the same
    "continuous" reading as a winner whose rise came in many small up-days.
    """
    win = formation - skip
    up = (log_ret > 0).rolling(win).mean().shift(skip)
    dn = (log_ret < 0).rolling(win).mean().shift(skip)
    cum = log_ret.cumsum()
    pret = cum.shift(skip) - cum.shift(formation)
    return np.sign(pret) * (dn - up)


def fip_momentum(log_ret: pd.DataFrame, *, formation: int = FIP_FORMATION,
                 skip: int = FIP_SKIP, floor: float = 0.0) -> pd.DataFrame:
    """Momentum weighted by how *continuously* it was delivered.

    The paper double-sorts on momentum and ID and reports the low-ID momentum
    spread. A double sort does not reduce to one panel, so this renders it as a
    continuous interaction: momentum scaled by a per-date weight that runs from
    1 for the most continuous name to ``floor`` for the most discrete.

    The weight is strictly positive, so scaling never flips a name's side — the
    signal still says "buy winners, sell losers", it just says it more loudly for
    the names whose past move looks like slow diffusion rather than a jump. That
    is a deliberate rendering choice and it is *weaker* than the paper's design:
    a double sort discards the middle, this one merely down-weights it.
    """
    cum = log_ret.cumsum()
    mom = cum.shift(skip) - cum.shift(formation)
    idisc = information_discreteness(log_ret, formation=formation, skip=skip)
    # Midpoint ranks, (k − ½)/n, not k/n. With the naive convention the single
    # most discrete name on every date gets weight exactly zero and drops out of
    # the cross-section altogether — which is not damping, it is deleting one
    # observation a day, and it puts that name at the *middle* of the subsequent
    # z-score rather than at the edge where the signal says it belongs.
    n = idisc.notna().sum(axis=1)
    pct = idisc.rank(axis=1).sub(0.5).div(n.replace(0, np.nan), axis=0)
    w = 1.0 - (1.0 - floor) * pct
    return mom * w


# ----------------------------------------------------------------------------
# Residual momentum — Blitz, Huij & Martens (2011)
# ----------------------------------------------------------------------------
RESMOM_FORMATION, RESMOM_SKIP = 252, 21


def residual_momentum(specific_returns: pd.DataFrame, *,
                      formation: int = RESMOM_FORMATION,
                      skip: int = RESMOM_SKIP,
                      standardize: bool = True) -> pd.DataFrame:
    """Momentum on factor-model residuals, scaled by residual volatility.

    ``specific_returns`` is the residual panel a factor risk model already
    produces (``FactorRiskModel.specific_returns_``) — the part of each stock's
    return that its factor exposures do not explain.

    Two things are being removed at once, and they matter for different reasons.
    Ordinary momentum carries large *dynamic factor bets*: after a value
    drawdown, the momentum portfolio is short value, and the crashes momentum is
    famous for are largely those bets unwinding. Residual momentum has the bets
    stripped out. The volatility scaling then removes the second problem — that a
    high-vol stock accumulates a bigger raw residual move for the same amount of
    information, so an unscaled residual momentum is partly a bet on volatility.

    The paper uses a 36-month Fama-French regression; using the platform's own
    Barra-style residuals is a *stronger* residualisation (industries and six
    styles, re-estimated daily), which should be reported as a deviation from the
    published construction rather than as an improvement.
    """
    cum = specific_returns.cumsum()
    resid_mom = cum.shift(skip) - cum.shift(formation)
    if not standardize:
        return resid_mom
    sd = specific_returns.rolling(formation - skip).std().shift(skip)
    return resid_mom / sd.replace(0, np.nan)


# ----------------------------------------------------------------------------
# Time-series momentum — Moskowitz, Ooi & Pedersen (2012)
# ----------------------------------------------------------------------------
TSMOM_LOOKBACK = 252
TSMOM_VOL_WINDOW = 63
TSMOM_VOL_TARGET = 0.40


def time_series_momentum(log_ret: pd.DataFrame, *,
                         lookback: int = TSMOM_LOOKBACK,
                         vol_window: int = TSMOM_VOL_WINDOW,
                         vol_target: float = TSMOM_VOL_TARGET,
                         binary: bool = True) -> pd.DataFrame:
    """Position in each asset from **its own** past return, vol-scaled.

    ``sign(r over lookback) · vol_target / σ_ex-ante``. Two features distinguish
    this from everything else in this module:

    * It is a **time-series** signal, not a cross-sectional one. It says "this
      asset has been going up, so hold it", with no reference to any peer. A
      dollar-neutral cross-sectional book structurally cannot express it — the
      resulting portfolio has a net long or short, which is the point.
    * The **volatility scaling is the strategy**, not a refinement. Equal-weight
      positions across assets whose volatilities differ by 10× would let one
      asset dominate; targeting constant risk per position is what makes the
      diversification across many assets do any work.

    ``binary=False`` uses the sign-preserving magnitude of the past return
    instead of its sign, which is the smoother variant common in practice.
    """
    cum = log_ret.cumsum()
    past = cum - cum.shift(lookback)
    direction = np.sign(past) if binary else past / past.abs().mean()
    vol = (log_ret.rolling(vol_window, min_periods=vol_window // 2).std()
           * np.sqrt(TRADING_DAYS_YEAR))
    return direction * (vol_target / vol.replace(0, np.nan))


TSMOM_MAX_LEVERAGE = 10.0


def tsmom_weights(positions: pd.DataFrame, *,
                  max_leverage: float = TSMOM_MAX_LEVERAGE) -> pd.DataFrame:
    """Vol-scaled positions → portfolio weights, the MOP way: ``pos / N``.

    The paper equal-weights the vol-scaled positions across assets, so total
    gross floats with how quiet the assets are (typically 3-5× on a liquid
    multi-asset panel) rather than being pinned to a constant.

    That distinction is not cosmetic, and getting it wrong is expensive in a
    specific and easily-missed way. Renormalising the whole book to a fixed
    gross *every day* means that when one asset's volatility moves, every other
    position is rescaled too — so the book "trades" all seventeen assets daily
    even when not a single trend has flipped. The phantom turnover that creates
    is not small: on this panel it inflated measured costs to roughly four times
    the strategy's gross return and turned a genuine +0.3 Sharpe into −1.4.

    The leverage control is therefore a **clip on each asset's own position**,
    which binds only for the handful of assets in an unusually quiet regime and
    leaves everything else untouched from day to day.
    """
    p = positions.clip(lower=-max_leverage, upper=max_leverage)
    return p.div(max(p.shape[1], 1))


def tsmom_portfolio_returns(positions: pd.DataFrame, log_ret: pd.DataFrame, *,
                            lag: int = 1,
                            max_leverage: float = TSMOM_MAX_LEVERAGE,
                            cost_bps: float = 0.0) -> pd.Series:
    """Net return of the TSMOM book.

    Costs are charged on **the same weights that earn the returns** — obvious
    when stated, and the single easiest thing to get wrong when position sizing
    and turnover are computed in two places.
    """
    w = tsmom_weights(positions, max_leverage=max_leverage).shift(lag)
    sret = np.expm1(log_ret).reindex_like(w)
    gross = (w * sret).sum(axis=1)
    if not cost_bps:
        return gross
    return gross - w.diff().abs().sum(axis=1) * (cost_bps / 1e4)


HYPOTHESES = {
    "bab": (
        "Betting against beta (Frazzini-Pedersen 2014): leverage-constrained "
        "investors bid up high-beta assets to gain exposure, so beta is priced "
        "too flat and low-beta names earn higher risk-adjusted returns."),
    "fip_mom": (
        "Frog-in-the-pan (Da-Gurun-Warachka 2014): information arriving in many "
        "small increments attracts less investor attention than the same "
        "information in a few jumps, so momentum built continuously is "
        "underreacted to more strongly and persists longer."),
    "resid_mom": (
        "Residual momentum (Blitz-Huij-Martens 2011): conventional momentum "
        "carries large dynamic factor bets whose unwinding causes its crashes; "
        "momentum measured on factor residuals isolates the underreaction and "
        "should survive risk adjustment better."),
    "tsmom": (
        "Time-series momentum (Moskowitz-Ooi-Pedersen 2012): an asset's own "
        "past twelve-month return predicts its next month, from initial "
        "underreaction followed by delayed overreaction, and vol-scaling across "
        "many asset classes diversifies the idiosyncratic component away."),
}


__all__ = ["frazzini_pedersen_beta", "betting_against_beta",
           "information_discreteness", "fip_momentum", "residual_momentum",
           "time_series_momentum", "tsmom_portfolio_returns", "HYPOTHESES"]
