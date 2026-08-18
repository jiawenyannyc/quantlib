"""Barra-style structural factor risk model  Σ = B · F · Bᵀ + Δ.

This is the canonical structural covariance source for the series.  It plugs
into the same :class:`~quantlib.covariance.CovarianceModel` interface as the
shrinkage baselines, so it can be benchmarked against them and dropped into any
optimiser that expects a covariance.

Pipeline (all point-in-time — every quantity at date ``t`` uses data ``≤ t``):

1. **Exposures ``B``** — cross-sectionally standardised style factors (market
   beta, size, momentum, short-term reversal, low-vol, liquidity) plus GICS
   industry dummies.  Built once over the whole panel by :func:`build_exposures`.
2. **Factor returns ``f`` and specific returns ``ε``** — a per-period
   cross-sectional WLS regression ``r_t = B_{t-1} f_t + ε_t`` with weights
   ∝ √mktcap (capped so mega-caps cannot dominate).  See :func:`factor_returns`.
3. **Factor covariance ``F``** — EWMA of the factor-return history, optionally
   Ledoit-Wolf shrunk and/or Newey-West adjusted.
4. **Specific variance ``Δ``** — diagonal EWMA of residual variance, shrunk
   toward a structural (size/liquidity) model and floored for conditioning.
5. **Assembly** — ``Σ = B F Bᵀ + Δ``; PSD by construction (``F`` PSD, ``Δ>0``).

Value/quality factors need a fundamentals pull the price/volume panel does not
have; :data:`STYLE_BUILDERS` leaves a clearly-marked hook rather than faking them.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .covariance import CovarianceModel, LedoitWolfCov, _nearest_psd

DEFAULT_STYLE_FACTORS = ["beta", "size", "momentum", "reversal", "lowvol", "liquidity"]


# ============================================================================
# Exposure construction (point-in-time, cross-sectionally standardised)
# ============================================================================
def _winsor_zscore(df: pd.DataFrame, z: float = 3.0) -> pd.DataFrame:
    """Cross-sectional (row-wise) z-score, winsorised at ±z, re-standardised."""
    mu = df.mean(axis=1)
    sd = df.std(axis=1).replace(0.0, np.nan)
    zc = df.sub(mu, axis=0).div(sd, axis=0).clip(-z, z)
    # re-standardise after clipping so the winsorised factor stays unit-variance
    mu2 = zc.mean(axis=1)
    sd2 = zc.std(axis=1).replace(0.0, np.nan)
    return zc.sub(mu2, axis=0).div(sd2, axis=0)


def _cap_weighted_market_return(simple_ret: pd.DataFrame,
                                mktcap: pd.DataFrame) -> pd.Series:
    """Cap-weighted market return using yesterday's weights (no look-ahead)."""
    w = mktcap.shift(1)
    w = w.div(w.sum(axis=1), axis=0)
    return (w * simple_ret).sum(axis=1)


def build_style_exposures(prices: pd.DataFrame, log_ret: pd.DataFrame,
                          mktcap: pd.DataFrame, adv: pd.DataFrame, *,
                          beta_window: int = 252, mom_formation: int = 252,
                          mom_skip: int = 21, reversal_window: int = 21,
                          vol_window: int = 126, adv_window: int = 21,
                          winsor_z: float = 3.0) -> dict[str, pd.DataFrame]:
    """Raw + standardised style exposures (each a date × name frame).

    Signs are chosen so a *positive* exposure means: high beta, large cap,
    strong momentum, recent *loser* (reversal), *low* volatility, high liquidity.
    Returns a dict of standardised (winsorised z-scored) exposures.
    """
    simple = np.expm1(log_ret)
    names = prices.columns

    # --- market beta: trailing cov(r_i, r_mkt) / var(r_mkt), PIT ---
    mkt = _cap_weighted_market_return(simple, mktcap)
    cov_im = simple.rolling(beta_window, min_periods=beta_window // 2).cov(mkt)
    var_m = mkt.rolling(beta_window, min_periods=beta_window // 2).var()
    beta = cov_im.div(var_m, axis=0)

    # --- size: log market cap ---
    size = np.log(mktcap.where(mktcap > 0))

    # --- momentum: 12-1 cumulative log return (skip most recent month) ---
    momentum = log_ret.shift(mom_skip).rolling(
        mom_formation - mom_skip, min_periods=(mom_formation - mom_skip) // 2).sum()

    # --- short-term reversal: negative of the trailing 1-month return ---
    reversal = -log_ret.rolling(reversal_window, min_periods=reversal_window // 2).sum()

    # --- low-vol: negative trailing realised vol (positive = defensive) ---
    lowvol = -log_ret.rolling(vol_window, min_periods=vol_window // 2).std()

    # --- liquidity: log trailing ADV ($) ---
    advt = adv.rolling(adv_window, min_periods=1).mean()
    liquidity = np.log(advt.where(advt > 0))

    raw = {"beta": beta, "size": size, "momentum": momentum,
           "reversal": reversal, "lowvol": lowvol, "liquidity": liquidity}
    return {k: _winsor_zscore(v.reindex(columns=names), winsor_z)
            for k, v in raw.items()}


def industry_dummies(sector: pd.Series, names) -> pd.DataFrame:
    """One-hot GICS-sector matrix (name × industry).  Static membership."""
    sec = sector.reindex(names).fillna("Unknown")
    dummies = pd.get_dummies(sec).astype(float)
    return dummies


def build_exposures(prices, log_ret, mktcap, adv, sector, *,
                    style_factors=None, **style_kwargs) -> "ExposurePanel":
    """Assemble the full point-in-time exposure panel (styles + industries).

    Returns an :class:`ExposurePanel` holding, for every date, the design matrix
    ``B_t`` (name × factor) restricted to names with complete exposures that day.
    """
    style_factors = style_factors or DEFAULT_STYLE_FACTORS
    styles = build_style_exposures(prices, log_ret, mktcap, adv, **style_kwargs)
    styles = {k: styles[k] for k in style_factors}
    inds = industry_dummies(sector, prices.columns)
    return ExposurePanel(styles, inds, list(prices.columns))


class ExposurePanel:
    """Point-in-time factor exposures with a fast per-date design-matrix view."""

    def __init__(self, styles: dict[str, pd.DataFrame], industries: pd.DataFrame,
                 names: list[str]):
        self.styles = styles
        self.industries = industries
        self.names = names
        self.style_factors = list(styles.keys())
        self.industry_factors = list(industries.columns)
        self.factors = self.style_factors + self.industry_factors
        self.dates = next(iter(styles.values())).index

    def matrix(self, asof) -> pd.DataFrame:
        """Design matrix ``B`` (name × factor) at the most recent date ≤ asof.

        Names missing any style exposure that day are dropped.
        """
        idx = self.dates[self.dates <= asof]
        if len(idx) == 0:
            return pd.DataFrame(columns=self.factors)
        t = idx[-1]
        style_mat = pd.DataFrame({f: self.styles[f].loc[t] for f in self.style_factors})
        style_mat = style_mat.dropna(how="any")
        keep = style_mat.index
        B = pd.concat([style_mat, self.industries.reindex(keep)], axis=1)
        return B.reindex(columns=self.factors)

    def style_frame(self, factor: str) -> pd.DataFrame:
        return self.styles[factor]


# ============================================================================
# Factor & specific returns via cross-sectional WLS
# ============================================================================
def _regression_weights(mktcap_row: pd.Series, scheme: str, cap_mult: float,
                         spec_var_row: pd.Series | None = None) -> pd.Series:
    if scheme == "sqrt_mktcap":
        w = np.sqrt(mktcap_row.clip(lower=0))
    elif scheme == "inv_specific" and spec_var_row is not None:
        w = 1.0 / spec_var_row.replace(0, np.nan)
    else:  # equal
        w = pd.Series(1.0, index=mktcap_row.index)
    w = w.replace([np.inf, -np.inf], np.nan).dropna()
    if len(w) == 0:
        return w
    cap = cap_mult * w.median()
    return w.clip(upper=cap)


def estimate_factor_returns(exposures: ExposurePanel, log_ret: pd.DataFrame,
                            mktcap: pd.DataFrame, *, weight_scheme="sqrt_mktcap",
                            weight_cap_mult=10.0, min_names=30,
                            progress=True) -> dict:
    """Per-period cross-sectional WLS ``r_t = B_{t-1} f_t + ε_t``.

    Returns ``{"factor_returns": DataFrame(date×factor),
               "specific_returns": DataFrame(date×name),
               "r2": Series(date)}``.

    ``r_t`` is the *simple* return on day ``t``; ``B_{t-1}`` are exposures known
    at the close of ``t-1`` (no look-ahead).  Names are the intersection of a
    valid design row and an observed return that day.
    """
    from tqdm import tqdm

    simple = np.expm1(log_ret)
    dates = exposures.dates
    dates = dates[dates.isin(simple.index)]
    factors = exposures.factors

    frets, sresids, r2s = {}, {}, {}
    it = tqdm(range(1, len(dates)), desc="factor returns", disable=not progress)
    for i in it:
        t, tm1 = dates[i], dates[i - 1]
        B = exposures.matrix(tm1)                    # known at t-1
        if B.shape[0] < min_names:
            continue
        r = simple.loc[t].reindex(B.index)
        w = _regression_weights(mktcap.loc[tm1].reindex(B.index),
                                weight_scheme, weight_cap_mult)
        common = B.index.intersection(r.dropna().index).intersection(w.index)
        if len(common) < min_names:
            continue
        Bc = B.loc[common]
        # drop industry columns with no members today (avoid singular design)
        nonempty = Bc.columns[(Bc != 0).any(axis=0)]
        Bc = Bc[nonempty]
        rc = r.loc[common].to_numpy()
        wc = w.loc[common].to_numpy()
        Bm = Bc.to_numpy()
        sw = np.sqrt(wc)
        Bw = Bm * sw[:, None]
        rw = rc * sw
        f, *_ = np.linalg.lstsq(Bw, rw, rcond=None)
        fitted = Bm @ f
        resid = rc - fitted
        frets[t] = pd.Series(f, index=nonempty)
        sresids[t] = pd.Series(resid, index=common)
        # weighted R^2
        ss_res = float((wc * resid ** 2).sum())
        ss_tot = float((wc * (rc - np.average(rc, weights=wc)) ** 2).sum())
        r2s[t] = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan

    factor_returns = pd.DataFrame(frets).T.reindex(columns=factors)
    specific_returns = pd.DataFrame(sresids).T.reindex(columns=exposures.names)
    r2 = pd.Series(r2s, name="wls_r2").sort_index()
    return {"factor_returns": factor_returns.sort_index(),
            "specific_returns": specific_returns.sort_index(),
            "r2": r2}


# ============================================================================
# Covariance-assembly helpers
# ============================================================================
def _ewma_weights(n: int, halflife: float) -> np.ndarray:
    lam = 0.5 ** (1.0 / halflife)
    w = lam ** np.arange(n - 1, -1, -1)
    return w / w.sum()


def ewma_cov(mat: np.ndarray, halflife: float) -> np.ndarray:
    """Zero-mean EWMA covariance of an (obs × k) array (newest row last)."""
    w = _ewma_weights(mat.shape[0], halflife)
    Xw = mat * w[:, None]
    return Xw.T @ mat


def newey_west_adjust(mat: np.ndarray, base: np.ndarray, lags: int) -> np.ndarray:
    """Add Bartlett-weighted autocovariances (serial-correlation correction)."""
    if lags <= 0:
        return base
    n = mat.shape[0]
    X = mat - mat.mean(axis=0, keepdims=True)
    out = base.copy()
    for l in range(1, lags + 1):
        if l >= n:
            break
        g = (X[l:].T @ X[:-l]) / n
        weight = 1.0 - l / (lags + 1.0)
        out = out + weight * (g + g.T)
    return _nearest_psd(out)


def shrink_to_scaled_identity(F: np.ndarray, intensity: float) -> np.ndarray:
    if intensity <= 0:
        return F
    k = F.shape[0]
    mu = np.trace(F) / k
    return (1.0 - intensity) * F + intensity * mu * np.eye(k)


# ============================================================================
# The model
# ============================================================================
class FactorRiskModel(CovarianceModel):
    """Structural factor risk model exposing the covariance interface plus the
    factor-model internals (exposures, factor covariance, specific variance,
    factor returns) that attribution and shadow-price analyses consume.

    Construct with the raw panels, call :meth:`build` once (or let :meth:`fit`
    trigger it), then query :meth:`cov`/:meth:`exposures`/… at any ``asof``.
    """

    def __init__(self, prices, log_ret, mktcap, adv, sector, *,
                 style_factors=None,
                 factor_halflife=90, specific_halflife=90,
                 factor_lw_shrink=True, newey_west_lags=0,
                 specific_shrink=0.25, specific_floor_pct=0.05,
                 factor_cov_min_obs=120, cov_lookback=750,
                 weight_scheme="sqrt_mktcap", weight_cap_mult=10.0,
                 min_names=30, style_kwargs=None, min_obs=60):
        super().__init__(lookback=None, min_obs=min_obs)
        self.prices, self.log_ret = prices, log_ret
        self.mktcap, self.adv, self.sector = mktcap, adv, sector
        self.style_factors = style_factors or DEFAULT_STYLE_FACTORS
        self.factor_halflife = factor_halflife
        self.specific_halflife = specific_halflife
        self.factor_lw_shrink = factor_lw_shrink
        self.newey_west_lags = newey_west_lags
        self.specific_shrink = specific_shrink
        self.specific_floor_pct = specific_floor_pct
        self.factor_cov_min_obs = factor_cov_min_obs
        self.cov_lookback = cov_lookback
        self.weight_scheme = weight_scheme
        self.weight_cap_mult = weight_cap_mult
        self.min_names = min_names
        self.style_kwargs = style_kwargs or {}
        self._built = False

    def _estimate(self, X):  # pragma: no cover - structural model overrides fit()
        raise NotImplementedError(
            "FactorRiskModel assembles Σ in .fit(asof=...); it does not use the "
            "window-covariance path of the base class.")

    # -- build (heavy, run once) -------------------------------------------
    def build(self, progress=True) -> "FactorRiskModel":
        self.exposures_ = build_exposures(
            self.prices, self.log_ret, self.mktcap, self.adv, self.sector,
            style_factors=self.style_factors, **self.style_kwargs)
        est = estimate_factor_returns(
            self.exposures_, self.log_ret, self.mktcap,
            weight_scheme=self.weight_scheme, weight_cap_mult=self.weight_cap_mult,
            min_names=self.min_names, progress=progress)
        self.factor_returns_ = est["factor_returns"]
        self.specific_returns_ = est["specific_returns"]
        self.wls_r2_ = est["r2"]
        # precompute rolling EWMA specific variance (date × name), zero-mean
        self._spec_var_ts = (self.specific_returns_.pow(2)
                             .ewm(halflife=self.specific_halflife, min_periods=20)
                             .mean())
        self.factors_ = self.exposures_.factors
        self._built = True
        return self

    def _ensure_built(self):
        if not self._built:
            self.build(progress=False)

    def fit(self, returns=None, asof=None) -> "FactorRiskModel":  # noqa: ARG002
        """Fit the model *as of* ``asof`` (build once, then assemble Σ there).

        ``returns`` is ignored — the model carries its own panels — but kept in
        the signature so it is drop-in compatible with the covariance interface.
        """
        self._ensure_built()
        self._asof = asof if asof is not None else self.factor_returns_.index[-1]
        B, F, spec = self._components(self._asof)
        self._B, self._F, self._spec = B, F, spec
        self.names_ = list(B.index)
        Bm, Fm = B.to_numpy(dtype=float), F.to_numpy(dtype=float)
        Sigma = Bm @ Fm @ Bm.T + np.diag(spec.to_numpy())
        self._cov = _nearest_psd(Sigma)
        return self

    @property
    def fitted_exposures(self) -> pd.DataFrame:
        """Exposure matrix B at the last ``.fit(asof)`` — row-aligned with
        ``names_`` / ``cov_df()``.  Public accessor so consumers (BookBuilder,
        shadow books) never reach into the private ``_B``."""
        if getattr(self, "_B", None) is None:
            raise RuntimeError("call .fit(asof=...) first")
        return self._B

    # -- components at a date ----------------------------------------------
    def _factor_cov(self, asof) -> pd.DataFrame:
        fr = self.factor_returns_
        hist = fr.loc[fr.index <= asof]
        if self.cov_lookback:
            hist = hist.iloc[-self.cov_lookback:]
        # keep factors with enough history at this asof
        good = hist.columns[hist.notna().sum() >= self.factor_cov_min_obs]
        hist = hist[good].fillna(0.0)
        mat = hist.to_numpy()
        F = ewma_cov(mat, self.factor_halflife)
        if self.newey_west_lags:
            F = newey_west_adjust(mat, F, self.newey_west_lags)
        if self.factor_lw_shrink and mat.shape[0] > mat.shape[1] + 2:
            intensity = LedoitWolfCov(lookback=None).fit(
                pd.DataFrame(mat)).shrinkage_
            F = shrink_to_scaled_identity(F, intensity)
        return pd.DataFrame(_nearest_psd(F), index=good, columns=good)

    def _specific_var(self, asof) -> pd.Series:
        sv = self._spec_var_ts
        idx = sv.index[sv.index <= asof]
        if len(idx) == 0:
            return pd.Series(dtype=float)
        row = sv.loc[idx[-1]].dropna()
        if row.empty:
            return row
        # structural shrinkage: regress log specific var on size & liquidity
        struct = self._structural_specific(asof, row)
        blended = (1 - self.specific_shrink) * row + self.specific_shrink * struct
        floor = np.nanpercentile(blended, self.specific_floor_pct * 100)
        return blended.clip(lower=floor)

    def _structural_specific(self, asof, empirical: pd.Series) -> pd.Series:
        """Fitted specific var from a cross-sectional log-var ~ size+liquidity OLS."""
        try:
            size = self.exposures_.styles["size"]
            liq = self.exposures_.styles["liquidity"]
            t = size.index[size.index <= asof][-1]
            X = pd.DataFrame({"size": size.loc[t], "liq": liq.loc[t]}).reindex(empirical.index)
            X = X.dropna()
            common = X.index.intersection(empirical.index)
            if len(common) < 20:
                return pd.Series(empirical.median(), index=empirical.index)
            y = np.log(empirical.loc[common].clip(lower=1e-12).to_numpy())
            A = np.column_stack([np.ones(len(common)), X.loc[common].to_numpy()])
            coef, *_ = np.linalg.lstsq(A, y, rcond=None)
            # predict for all names (missing style -> mean prediction)
            Xall = X.reindex(empirical.index)
            Aall = np.column_stack([np.ones(len(empirical)),
                                    Xall.fillna(Xall.mean()).to_numpy()])
            return pd.Series(np.exp(Aall @ coef), index=empirical.index)
        except Exception:  # noqa: BLE001 - structural prior is a fallback anyway
            return pd.Series(empirical.median(), index=empirical.index)

    def _components(self, asof):
        B = self.exposures_.matrix(asof)
        F = self._factor_cov(asof)
        spec = self._specific_var(asof)
        # align names & factors across the three pieces
        names = B.index.intersection(spec.index)
        B = B.loc[names, F.columns]
        spec = spec.loc[names]
        return B, F.loc[B.columns, B.columns], spec

    # -- public factor-model accessors -------------------------------------
    def exposures(self, asof=None) -> pd.DataFrame:
        self._ensure_built()
        return self.exposures_.matrix(self._resolve(asof))

    def factor_cov(self, asof=None) -> pd.DataFrame:
        self._ensure_built()
        return self._factor_cov(self._resolve(asof))

    def specific_var(self, asof=None) -> pd.Series:
        self._ensure_built()
        return self._specific_var(self._resolve(asof))

    def factor_returns(self) -> pd.DataFrame:
        self._ensure_built()
        return self.factor_returns_

    def variance_decomposition(self, asof=None) -> dict:
        """Portfolio-agnostic factor-vs-specific split of average asset variance."""
        self._ensure_built()
        B, F, spec = self._components(self._resolve(asof))
        common = np.diag(B.to_numpy() @ F.to_numpy() @ B.to_numpy().T)
        fac = float(np.mean(common))
        spc = float(np.mean(spec.to_numpy()))
        return {"factor_var": fac, "specific_var": spc,
                "factor_frac": fac / (fac + spc) if (fac + spc) > 0 else np.nan}

    def condition_number(self, asof=None) -> float:
        self.fit(asof=self._resolve(asof))
        w = np.linalg.eigvalsh(self._cov)
        return float(w.max() / max(w.min(), 1e-18))

    def _resolve(self, asof):
        if asof is not None:
            return asof
        return getattr(self, "_asof", self.factor_returns_.index[-1])


__all__ = [
    "FactorRiskModel", "ExposurePanel", "build_exposures",
    "build_style_exposures", "estimate_factor_returns", "industry_dummies",
]
