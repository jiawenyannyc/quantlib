"""Declarative signal specs and a point-in-time feature store.

This is the *input* layer of the alpha-research engine.  A signal is described
once by a :class:`SignalSpec` — a hashable, versioned record carrying not just
how to build the signal but *why* it should work (its economic hypothesis) and
*who* proposed it (a human or an AI agent).  Panels are persisted through a
:class:`FeatureStore` that stamps every write with a data *vintage* and, on
read, refuses to hand back rows dated after a requested ``asof`` — the storage
discipline that keeps lookahead alpha from leaking in once we move past OHLCV
into fundamentals, estimates and text.

The spec's ``fingerprint`` is the identity used by the trials ledger in
:mod:`quantlib.research`, so every distinct configuration ever evaluated is
counted exactly once when we deflate a Sharpe for the number of trials.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone

import numpy as np
import pandas as pd


# ----------------------------------------------------------------------------
# Signal specification
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class SignalSpec:
    """A declarative, versioned description of one alpha signal.

    ``name``                short unique identifier (also the feature-store key).
    ``economic_hypothesis`` one-line ex-ante rationale — *required*: a signal with
                            no story is data-mining, and the harness treats the
                            hypothesis as a first-class filter.
    ``author``              "human" or "AI" (agent-proposed signals are tagged so
                            their false-discovery pressure can be tracked).
    ``lag``                 trading-day lag applied before the signal is used to
                            trade, enforcing that information is actually
                            available at decision time (default 1).
    ``universe``            universe label the panel is defined on.
    ``neutralize_to``       factor names the signal is intended to be neutral to
                            (recorded intent; applied by the harness when a risk
                            model is supplied).
    ``winsor``              cross-sectional winsorization sigma used upstream.
    ``data_vintage``        provenance tag of the raw inputs, e.g. "ohlcv@2026-06-24".
    ``params``              free-form transform parameters (windows, etc.).
    ``tags``                arbitrary labels (frontier, dataset, ...).
    """
    name: str
    economic_hypothesis: str
    author: str = "human"
    lag: int = 1
    universe: str = "sp500"
    neutralize_to: tuple[str, ...] = ()
    winsor: float = 3.0
    data_vintage: str = ""
    params: dict = field(default_factory=dict)
    tags: tuple[str, ...] = ()

    def __post_init__(self):
        if not self.economic_hypothesis or not self.economic_hypothesis.strip():
            raise ValueError(
                f"SignalSpec {self.name!r} needs an economic_hypothesis "
                "(a signal with no ex-ante story is data-mining)."
            )
        if self.author not in ("human", "AI"):
            raise ValueError("author must be 'human' or 'AI'")

    def fingerprint(self) -> str:
        """Stable content hash used as the ledger identity of this configuration.

        Two specs that would trade identically hash the same; the hypothesis and
        author text do *not* enter the hash (renaming the story is not a new
        trial, changing the transform is).
        """
        payload = {
            "name": self.name,
            "lag": self.lag,
            "universe": self.universe,
            "neutralize_to": sorted(self.neutralize_to),
            "winsor": self.winsor,
            "data_vintage": self.data_vintage,
            "params": {k: self.params[k] for k in sorted(self.params)},
        }
        blob = json.dumps(payload, sort_keys=True, default=str).encode()
        return hashlib.sha1(blob).hexdigest()[:16]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["fingerprint"] = self.fingerprint()
        return d


# ----------------------------------------------------------------------------
# Point-in-time feature store
# ----------------------------------------------------------------------------
class FeatureStore:
    """Parquet-backed store of ``date × name`` signal panels with vintage metadata.

    Each panel is written next to a small JSON sidecar recording its data
    vintage and creation time.  :meth:`get` optionally truncates the panel to
    rows on or before an ``asof`` timestamp, so a caller can never accidentally
    read future observations of a stored feature.
    """

    def __init__(self, root: str):
        self.root = root
        os.makedirs(root, exist_ok=True)

    def _paths(self, name: str) -> tuple[str, str]:
        return (os.path.join(self.root, f"{name}.parquet"),
                os.path.join(self.root, f"{name}.meta.json"))

    def has(self, name: str) -> bool:
        return os.path.exists(self._paths(name)[0])

    def put(self, name: str, panel: pd.DataFrame, *, vintage: str,
            overwrite: bool = True) -> None:
        """Persist a ``date × name`` panel, stamping it with ``vintage``."""
        pq, meta = self._paths(name)
        if os.path.exists(pq) and not overwrite:
            raise FileExistsError(f"feature {name!r} exists; pass overwrite=True")
        if not isinstance(panel.index, pd.DatetimeIndex):
            raise TypeError("panel must be indexed by a DatetimeIndex (dates)")
        panel = panel.sort_index()
        panel.to_parquet(pq)
        with open(meta, "w") as fh:
            json.dump({
                "name": name,
                "vintage": vintage,
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "start": str(panel.index[0].date()),
                "end": str(panel.index[-1].date()),
                "shape": list(panel.shape),
            }, fh, indent=2)

    def get(self, name: str, asof=None) -> pd.DataFrame:
        """Read a stored panel, truncated to rows ``<= asof`` when given."""
        pq = self._paths(name)[0]
        if not os.path.exists(pq):
            raise KeyError(f"feature {name!r} not in store {self.root!r}")
        panel = pd.read_parquet(pq)
        if asof is not None:
            panel = panel.loc[:pd.Timestamp(asof)]
        return panel

    def meta(self, name: str) -> dict:
        m = self._paths(name)[1]
        if not os.path.exists(m):
            raise KeyError(f"no metadata for feature {name!r}")
        with open(m) as fh:
            return json.load(fh)

    def list(self) -> list[str]:
        return sorted(f[:-len(".parquet")] for f in os.listdir(self.root)
                      if f.endswith(".parquet"))


# ----------------------------------------------------------------------------
# Parameterised price-signal formulas
# ----------------------------------------------------------------------------
# The incumbent five, written **once**, with their windows as arguments. Two
# studies each carrying a private copy of "momentum" is how two studies end up
# measuring two different things and never noticing; and the parameterisation is
# what makes the search auditable — a deflated Sharpe can only charge for the
# grid that was tried if the grid can be enumerated, which means the windows have
# to be arguments rather than constants baked into five separate functions.
#
# Raw (un-standardised) output: cross-sectional z-scoring lives in
# :func:`quantlib.weights.cross_sectional_z`, which this module may not import
# (same layer). Callers apply it.
TRADING_DAYS_YEAR = 252

# The promoted configuration of each signal — the one that became the incumbent.
PRICE_SIGNAL_DEFAULTS = {
    "mom_12_1":    {"formation": 252, "skip": 21},
    "voladj_mom":  {"formation": 252, "vol_window": 126},
    "reversal_1w": {"window": 5},
    "str_1m":      {"window": 21},
    "low_vol":     {"window": 126},
}


def momentum(log_ret: pd.DataFrame, formation: int = 252,
             skip: int = 21) -> pd.DataFrame:
    """Cumulative return from ``t-formation`` to ``t-skip`` (12-1 by default)."""
    cum = log_ret.cumsum()
    return cum.shift(skip) - cum.shift(formation)


def voladj_momentum(log_ret: pd.DataFrame, formation: int = 252, skip: int = 21,
                    vol_window: int = 126) -> pd.DataFrame:
    """Momentum divided by trailing annualised volatility."""
    vol = log_ret.rolling(vol_window).std() * np.sqrt(TRADING_DAYS_YEAR)
    return momentum(log_ret, formation, skip) / vol.replace(0, np.nan)


def reversal(log_ret: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    """Negated trailing return — short-horizon mean reversion."""
    return -log_ret.rolling(window).sum()


def low_volatility(log_ret: pd.DataFrame, window: int = 126) -> pd.DataFrame:
    """Negated trailing annualised volatility."""
    return -log_ret.rolling(window).std() * np.sqrt(TRADING_DAYS_YEAR)


PRICE_SIGNALS = {
    "mom_12_1": momentum,
    "voladj_mom": voladj_momentum,
    "reversal_1w": reversal,
    "str_1m": reversal,
    "low_vol": low_volatility,
}


def price_signal(name: str, log_ret: pd.DataFrame, **params) -> pd.DataFrame:
    """Build one raw price signal by name, defaults filled from
    :data:`PRICE_SIGNAL_DEFAULTS`."""
    if name not in PRICE_SIGNALS:
        raise KeyError(f"unknown price signal {name!r}")
    kw = dict(PRICE_SIGNAL_DEFAULTS[name])
    kw.update(params)
    return PRICE_SIGNALS[name](log_ret, **kw)


__all__ = ["SignalSpec", "FeatureStore", "PRICE_SIGNALS",
           "PRICE_SIGNAL_DEFAULTS", "price_signal", "momentum",
           "voladj_momentum", "reversal", "low_volatility"]
