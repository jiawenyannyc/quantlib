"""Canonical access to the shared research dataset — one front door.

Every project pointed its own ``config.py`` at the same parquet caches by relative
path and several rebuilt the P05 factor risk model from scratch through a
``sys.path`` hack into the model project. This module centralizes both:

* :func:`research_registry` / :func:`load_panel` / :func:`load_signals` /
  :func:`sp500_universe` — the shared price panel, derived signals and
  point-in-time membership, behind :class:`quantlib.data.DataRegistry`.
* :func:`cached_risk_model` — the canonical Barra-style :class:`FactorRiskModel`
  with the promoted P05 build parameters, built once and disk-cached (an ~8 s
  build shared across every consumer, replacing the old cross-project import).

Data lives under the repo's dataset directories; paths are resolved from this
file's location so the module moves with the package.
"""
from __future__ import annotations

import os
import pickle

import numpy as np
import pandas as pd

from .data import DataRegistry, Universe

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# The canonical shared data store — one top-level ``data/`` directory holding the
# price panel, the alpha signal store, and factor-model metadata. Studies read it
# through the helpers below (``panel_dir`` / ``signals_dir`` / ``risk_dir``) and
# never hardcode sibling folder names, so a relocation is a single edit here.
_DATA_DIR = os.path.join(_REPO, "data")
_PANEL_DIR = os.path.join(_DATA_DIR, "panel")      # price/return/ADV/volume panel
_RISK_DIR = os.path.join(_DATA_DIR, "risk")        # factor-model metadata
_SIGNALS_DIR = os.path.join(_DATA_DIR, "signals")  # the alpha signal store
# The survivorship-aware S&P 1500 panel (project 16). Kept beside the incumbent
# panel rather than replacing it: every earlier study's numbers are tied to the
# 200-name current-members vintage, and silently swapping the data underneath
# them would invalidate published results with no diff to show for it.
_PANEL_V2_DIR = os.path.join(_DATA_DIR, "panel_sp1500")
_SIGNAL_NAMES = ("mom_12_1", "voladj_mom", "reversal_1w", "str_1m", "low_vol")
_SIGNAL_DIRS = {n: _SIGNALS_DIR for n in _SIGNAL_NAMES}
_CACHE_DIR = os.path.join(_REPO, ".quantlib_cache")

CONSTITUENTS_CSV = os.path.join(_PANEL_DIR, "sp500_constituents.csv")
PANEL_VINTAGE = "yfinance@2026-07"


def repo_root() -> str:
    """Absolute path to the repo root (resolved from this file, so it moves with
    the package)."""
    return _REPO


def data_dir(*parts: str) -> str:
    """A path under the canonical shared data store (``<repo>/data/...``)."""
    return os.path.join(_DATA_DIR, *parts)


def panel_dir() -> str:
    """The shared price/return/ADV panel directory (``data/panel``)."""
    return _PANEL_DIR


def signals_dir() -> str:
    """The shared alpha signal store (``data/signals``) — the producer/consumer
    hand-off documented in ``docs/SIGNAL_STORE_CONTRACT.md``."""
    return _SIGNALS_DIR


def risk_dir() -> str:
    """The shared factor-model metadata directory (``data/risk``)."""
    return _RISK_DIR


def panel_sp1500_dir() -> str:
    """The survivorship-aware S&P 1500 panel directory (``data/panel_sp1500``)."""
    return _PANEL_V2_DIR


_GOVERNANCE_DIR = os.path.join(_DATA_DIR, "governance")


def governance_dir() -> str:
    """Repo-level governance store (``data/governance``).

    The trials ledger and the holdout-touch log live here rather than under any
    one study's ``results/``, because both are properties of *the repository's
    entire search history*, not of a study. A per-study ledger that a study
    rebuilds on each run charges the search nothing, which silently turns the
    deflated Sharpe into a decoration — see :class:`quantlib.research.TrialsLedger`.
    """
    os.makedirs(_GOVERNANCE_DIR, exist_ok=True)
    return _GOVERNANCE_DIR


TRIALS_LEDGER_CSV = os.path.join(_GOVERNANCE_DIR, "trials_ledger.csv")
HOLDOUT_LOG_CSV = os.path.join(_GOVERNANCE_DIR, "holdout_touches.csv")


SP1500_MEMBERSHIP_CSV = os.path.join(_PANEL_V2_DIR, "index_membership.csv")
SP1500_VINTAGE = "wiki+yfinance@2026-07-27"

_SIGNALS_V2_DIR = os.path.join(_DATA_DIR, "signals_sp1500")


def signals_sp1500_dir() -> str:
    """Signal store for the S&P 900 panel (``data/signals_sp1500``)."""
    os.makedirs(_SIGNALS_V2_DIR, exist_ok=True)
    return _SIGNALS_V2_DIR


def sp1500_signals(names=None) -> dict:
    """The incumbent signals as computed on the survivorship-aware panel.

    Already PIT-masked and liquidity-screened by the study that produced them —
    a consumer must not re-apply the membership mask, and must not recompute the
    formulas from the raw panel, because a second implementation of "momentum"
    is a second definition of it.
    """
    d = signals_sp1500_dir()
    names = names or list(_SIGNAL_NAMES)
    return {n: pd.read_parquet(os.path.join(d, f"{n}.parquet")) for n in names}


def sp1500_registry() -> DataRegistry:
    """The S&P 1500 panel behind the same ``load(name, asof=)`` front door.

    The caveats are not decoration: this panel *includes* names that left the
    indices, but only those a free provider still serves, so the residual hole
    is real and is recorded in ``results/coverage_report.csv``.
    """
    reg = DataRegistry()
    caveats = ("point-in-time index membership (S&P 500/400/600)",
               "includes delisted names where recoverable — see coverage_report.csv",
               "delisting returns are a parameter, not baked in",
               "S&P 600 membership only reconstructable from 2021-03")
    for nm, fn in (("prices", "prices.parquet"),
                   ("log_returns", "log_returns.parquet"),
                   ("adv", "adv_dollar.parquet"),
                   ("dollar_volume", "dollar_volume.parquet")):
        reg.register_parquet(nm, os.path.join(_PANEL_V2_DIR, fn), SP1500_VINTAGE,
                             caveats=caveats, universe="sp1500-pit")
    return reg


def sp1500_panel() -> dict:
    """The S&P 900 panel dict the risk model consumes.

    Same keys as :func:`load_panel` so :func:`build_risk_model` takes either.
    ``sector`` is the *last known* GICS classification per name, reconstructed
    from the cached Wikipedia revisions — which is what gives the departed names
    an industry at all. Classifying them "Unknown" would put every acquisition
    and bankruptcy in one industry bucket, so the industry factors would be
    estimated on survivors and applied to everyone: the survivorship hole
    wearing a different hat.
    """
    d = _PANEL_V2_DIR
    prices = pd.read_parquet(os.path.join(d, "prices.parquet"))
    log_ret = pd.read_parquet(os.path.join(d, "log_returns.parquet"))
    adv = pd.read_parquet(os.path.join(d, "adv_dollar.parquet"))
    mktcap = pd.read_parquet(os.path.join(d, "market_cap.parquet"))
    return {"prices": prices, "log_ret": log_ret, "adv": adv,
            "mktcap": mktcap.reindex_like(prices),
            "sector": sp1500_sector_map().reindex(prices.columns).fillna("Unknown")}


def sp1500_sector_map() -> pd.Series:
    """Ticker → last known GICS sector.

    Derived from ``sector_history.csv`` when the cached parquet is absent, which
    is the normal state of a fresh clone: the history is version-controlled (it
    is small and reconstructing it needs the 88 MB Wikipedia revision cache),
    while every parquet under the panel directory is gitignored as regenerable.
    A loader that required the parquet would make the tracked history useless.
    """
    d = _PANEL_V2_DIR
    pq = os.path.join(d, "sector_map.parquet")
    if os.path.exists(pq):
        return pd.read_parquet(pq)["sector"]
    hist = sp1500_sector_history()
    return (hist.sort_values("date").groupby("ticker")["sector"].last()
            .rename("sector"))


def sp1500_sector_history() -> pd.DataFrame:
    """(date, ticker, sector) — the point-in-time classification record.

    Kept alongside the static map because 201 names were reclassified at least
    once (the 2018 GICS Communication Services reshuffle, plus genuine sector
    migrations), and a study that needs PIT industries rather than a single
    label should use this rather than backdating today's.
    """
    return pd.read_csv(os.path.join(_PANEL_V2_DIR, "sector_history.csv"),
                       parse_dates=["date"])


def sp1500_universe(indices=("sp500", "sp400"), valid_from: bool = True) -> Universe:
    """Point-in-time S&P membership from the reconstructed history.

    Defaults to the **S&P 900** (500 + 400) because that is the widest universe
    whose membership is trustworthy across the 2011-2019 in-sample window; the
    S&P 600 page only yields a clean constituent list from 2021, so including it
    earlier would reintroduce the survivorship bias this panel exists to remove.
    """
    return Universe.from_membership_table(SP1500_MEMBERSHIP_CSV,
                                          indices=indices, valid_from=valid_from)

# Promoted P05 factor-model build parameters (the canonical model config).
RISK_MODEL_PARAMS = dict(
    factor_halflife=90, specific_halflife=90, factor_lw_shrink=True,
    newey_west_lags=0, specific_shrink=0.25, specific_floor_pct=0.05,
    factor_cov_min_obs=120, weight_scheme="sqrt_mktcap", weight_cap_mult=10.0,
    min_names=30,
    style_kwargs=dict(beta_window=252, mom_formation=252, mom_skip=21,
                      reversal_window=21, vol_window=126, adv_window=21,
                      winsor_z=3.0))
STYLE_FACTORS = ["beta", "size", "momentum", "reversal", "lowvol", "liquidity"]
START_DATE, END_DATE = "2010-01-01", "2026-07-11"


# ----------------------------------------------------------------------------
# Price panel, signals, universe
# ----------------------------------------------------------------------------
def _pq(path):
    return lambda: pd.read_parquet(path)


def research_registry() -> DataRegistry:
    """The shared dataset behind one ``load(name, asof=)`` front door."""
    reg = DataRegistry()
    reg.register_parquet("prices", os.path.join(_PANEL_DIR, "prices.parquet"),
                         PANEL_VINTAGE, caveats=("survivorship: current members",))
    reg.register_parquet("log_returns", os.path.join(_PANEL_DIR, "log_returns.parquet"),
                         PANEL_VINTAGE, caveats=("survivorship: current members",))
    reg.register_parquet("adv", os.path.join(_PANEL_DIR, "adv_dollar.parquet"),
                         PANEL_VINTAGE)
    reg.register_parquet("mktcap", os.path.join(_RISK_DIR, "market_cap.parquet"),
                         PANEL_VINTAGE)
    for name, d in _SIGNAL_DIRS.items():
        reg.register_parquet(name, os.path.join(d, f"{name}.parquet"),
                             "derived@2026-07", kind="panel")
    return reg


def load_panel() -> dict:
    """The masked price panel dict (prices/log_ret/adv/mktcap/sector) the risk
    model and most projects consume, restricted to the canonical date range."""
    reg = research_registry()
    prices, log_ret = reg.load("prices"), reg.load("log_returns")
    adv, mktcap = reg.load("adv"), reg.load("mktcap")
    sector = pd.read_parquet(os.path.join(_RISK_DIR, "sector_map.parquet"))["sector"]
    m = (log_ret.index >= pd.Timestamp(START_DATE)) & (log_ret.index <= pd.Timestamp(END_DATE))
    return {"prices": prices[m], "log_ret": log_ret[m], "adv": adv[m],
            "mktcap": mktcap[m], "sector": sector}


def load_signals(names=None) -> dict:
    reg = research_registry()
    names = names or list(_SIGNAL_DIRS)
    return {n: reg.load(n) for n in names}


def sp500_universe(tickers=None) -> Universe:
    """Point-in-time S&P 500 membership from the constituents file."""
    return Universe.from_constituents_csv(CONSTITUENTS_CSV, tickers=tickers)


# ----------------------------------------------------------------------------
# Cached factor risk model (promoted from project_05)
# ----------------------------------------------------------------------------
def build_risk_model(panel: dict | None = None, progress: bool = True):
    """Build the canonical FactorRiskModel from the shared panel (no cache)."""
    from .riskmodel import FactorRiskModel          # lazy: keep datasets' static deps low
    p = panel or load_panel()
    m = FactorRiskModel(p["prices"], p["log_ret"], p["mktcap"], p["adv"],
                        p["sector"], **RISK_MODEL_PARAMS)
    m.build(progress=progress)
    return m


def cached_risk_model(force: bool = False, progress: bool = False):
    """Canonical risk model, disk-cached under ``.quantlib_cache/`` (gitignored).

    The one expensive shared artifact; every consumer (construction, shadow,
    attribution, dashboard, research factor-neutral eval) gets the same object
    without rebuilding or reaching into the model project.
    """
    return _cached_model("risk_model.pkl", load_panel, force, progress)


def cached_risk_model_sp1500(force: bool = False, progress: bool = False):
    """The risk model built on the survivorship-aware S&P 900 panel.

    A *separate* cache entry from :func:`cached_risk_model`, not a replacement:
    every published result from projects 05/08/09/14 is tied to the 200-name
    model, and silently swapping the risk model underneath them would invalidate
    those numbers with no diff to show for it. New work on the wide panel uses
    this one — factor-neutral evaluation there was unavailable until it existed,
    which was the single largest gap in the harness after project 17.
    """
    return _cached_model("risk_model_sp1500.pkl", sp1500_panel, force, progress)


def _cached_model(fname: str, panel_fn, force: bool, progress: bool):
    os.makedirs(_CACHE_DIR, exist_ok=True)
    cache = os.path.join(_CACHE_DIR, fname)
    if os.path.exists(cache) and not force:
        try:
            with open(cache, "rb") as fh:
                return pickle.load(fh)
        except Exception:
            pass                                     # corrupt cache → rebuild
    m = build_risk_model(panel_fn(), progress=progress)
    with open(cache, "wb") as fh:
        pickle.dump(m, fh)
    return m


__all__ = ["research_registry", "load_panel", "load_signals", "sp500_universe",
           "build_risk_model", "cached_risk_model", "CONSTITUENTS_CSV",
           "STYLE_FACTORS", "RISK_MODEL_PARAMS",
           "repo_root", "data_dir", "panel_dir", "signals_dir", "risk_dir",
           "panel_sp1500_dir", "sp1500_registry", "sp1500_universe",
           "SP1500_MEMBERSHIP_CSV", "SP1500_VINTAGE",
           "signals_sp1500_dir", "sp1500_signals",
           "sp1500_panel", "sp1500_sector_history", "sp1500_sector_map",
           "cached_risk_model_sp1500",
           "governance_dir", "TRIALS_LEDGER_CSV", "HOLDOUT_LOG_CSV"]
