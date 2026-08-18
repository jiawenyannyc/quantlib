"""L0 data platform: a dataset registry and a point-in-time universe service.

The research stack has grown a dozen parquet caches found by path convention. This
module gives them one front door with lineage, and adds the piece the panel never
had: **point-in-time index membership**. Today every signal trades a name across
the whole sample even though ~20% of the panel joined the S&P 500 *after* the
backtest start — an inclusion look-ahead that flatters early-period returns. The
``Universe`` service masks each name to the dates it was actually a member, and the
registry records which datasets carry which caveats.

Two membership biases are distinct:
  * **inclusion look-ahead** — trading a current member before its add date
    (quantifiable here, from the constituents' "Date added");
  * **survivorship** proper — names that were in the index but were later removed
    and are absent from the panel entirely (needs delisting data — a vendor hook).
The Universe handles the first exactly and documents the second honestly.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd


# ----------------------------------------------------------------------------
# Dataset registry
# ----------------------------------------------------------------------------
@dataclass
class DatasetSpec:
    """Provenance record for one dataset behind the registry's front door."""
    name: str
    loader: Callable[[], object]
    vintage: str                       # e.g. "yfinance@2024-06" or "edgar@2026-07"
    kind: str = "panel"                # panel | table | events
    caveats: tuple[str, ...] = ()      # known biases/limitations, stated not hidden
    universe: str = "sp500-current"


class DataRegistry:
    """One ``load(name, asof=None)`` front door with lineage and caveats.

    Panels are truncated to ``rows <= asof`` on read (PIT), mirroring the
    FeatureStore contract, so no consumer can accidentally read the future.
    """

    def __init__(self):
        self._specs: dict[str, DatasetSpec] = {}
        self._cache: dict[str, object] = {}

    def register(self, spec: DatasetSpec) -> None:
        self._specs[spec.name] = spec

    def register_parquet(self, name: str, path: str, vintage: str, **kw) -> None:
        self.register(DatasetSpec(name, lambda p=path: pd.read_parquet(p),
                                  vintage, **kw))

    def spec(self, name: str) -> DatasetSpec:
        if name not in self._specs:
            raise KeyError(f"dataset {name!r} not registered; have {self.list()}")
        return self._specs[name]

    def load(self, name: str, asof=None):
        if name not in self._cache:
            self._cache[name] = self._specs[name].loader() if name in self._specs \
                else self.spec(name).loader()
        obj = self._cache[name]
        if asof is not None and isinstance(obj, pd.DataFrame) \
                and isinstance(obj.index, pd.DatetimeIndex):
            return obj.loc[:pd.Timestamp(asof)]
        return obj

    def list(self) -> list[str]:
        return sorted(self._specs)

    def lineage(self) -> pd.DataFrame:
        return pd.DataFrame([
            {"name": s.name, "vintage": s.vintage, "kind": s.kind,
             "universe": s.universe, "caveats": "; ".join(s.caveats)}
            for s in self._specs.values()]).set_index("name")


# ----------------------------------------------------------------------------
# Point-in-time universe
# ----------------------------------------------------------------------------
@dataclass
class Universe:
    """Point-in-time index membership.

    ``members`` is a table with columns (ticker, date_added, date_removed);
    ``date_removed`` NaT means still a member, ``date_added`` NaT means the name
    was already a member before the observation window opened. All the masking
    logic is derived from it, so a richer source (Wikipedia change log, or a
    vendor's delisting table) is a drop-in replacement for the constituents-file
    default.

    A ticker may appear on **several rows**: index membership is not monotone —
    names get dropped in a rebalance and re-added years later, and each stint is
    its own interval. Membership is the union of a ticker's intervals, so a gap
    between two stints is correctly excluded rather than bridged.
    """
    members: pd.DataFrame
    name: str = "sp500-pit"

    def __post_init__(self):
        m = self.members.copy()
        m["date_added"] = pd.to_datetime(m["date_added"], errors="coerce")
        if "date_removed" not in m:
            m["date_removed"] = pd.NaT
        m["date_removed"] = pd.to_datetime(m["date_removed"], errors="coerce")
        self.members = m.reset_index(drop=True)

    def intervals(self, ticker: str) -> pd.DataFrame:
        """Every membership stint recorded for one ticker."""
        return self.members[self.members["ticker"] == ticker]

    def is_member(self, ticker: str, asof) -> bool:
        rows = self.intervals(ticker)
        if rows.empty:
            return False
        d = pd.Timestamp(asof)
        for _, r in rows.iterrows():
            if pd.notna(r["date_added"]) and d < r["date_added"]:
                continue
            if pd.notna(r["date_removed"]) and d >= r["date_removed"]:
                continue
            return True
        return False

    def active(self, asof) -> list[str]:
        return sorted({t for t in self.members["ticker"] if self.is_member(t, asof)})

    def membership_mask(self, index: pd.DatetimeIndex, columns) -> pd.DataFrame:
        """Boolean ``date × name`` panel: True where the name is a member."""
        idx = pd.DatetimeIndex(index)
        cols = list(columns)
        mask = pd.DataFrame(False, index=idx, columns=cols)
        wanted = set(cols)
        for t, grp in self.members.groupby("ticker", sort=False):
            if t not in wanted:
                continue
            col = np.zeros(len(idx), dtype=bool)
            for _, r in grp.iterrows():
                stint = np.ones(len(idx), dtype=bool)
                if pd.notna(r["date_added"]):
                    stint &= np.asarray(idx >= r["date_added"], dtype=bool)
                if pd.notna(r["date_removed"]):
                    stint &= np.asarray(idx < r["date_removed"], dtype=bool)
                col |= stint
            mask[t] = col
        return mask

    def n_members(self, index: pd.DatetimeIndex) -> pd.Series:
        """Cross-section size through time — the breadth actually available."""
        cols = sorted(set(self.members["ticker"]))
        return self.membership_mask(index, cols).sum(axis=1)

    def exit_events(self) -> pd.DataFrame:
        """Stints that ended: (ticker, date_removed, exit_class) if classified.

        The consumer of this is the delisting-return step: a name that leaves the
        panel must be given a terminal return, and *why* it left decides which.
        """
        out = self.members[self.members["date_removed"].notna()].copy()
        keep = [c for c in ("ticker", "date_removed", "exit_class", "exit_reason",
                            "index", "currently_in_index") if c in out.columns]
        return out[keep].sort_values("date_removed").reset_index(drop=True)

    @classmethod
    def from_membership_table(cls, path_or_df, name: str = "sp1500-pit",
                              indices=None, valid_from: bool = True) -> "Universe":
        """Build from a reconstructed membership table (the P16 output).

        ``indices`` optionally restricts to a subset (e.g. ``("sp500","sp400")``).
        With ``valid_from=True`` any stint observed **before** its index's
        ``pit_valid_from`` is dropped: in that region the reconstruction cannot
        see removals, so trading it would silently reintroduce survivorship bias.
        """
        df = (pd.read_csv(path_or_df) if isinstance(path_or_df, str)
              else path_or_df.copy())
        if indices is not None:
            df = df[df["index"].isin(list(indices))]
        if valid_from and "pit_valid_from" in df:
            vf = pd.to_datetime(df["pit_valid_from"], errors="coerce")
            rem = pd.to_datetime(df["date_removed"], errors="coerce")
            add = pd.to_datetime(df["date_added"], errors="coerce")
            # keep stints that extend at or beyond the trustworthy window
            keep = rem.isna() | (rem >= vf)
            df, vf, add = df[keep], vf[keep], add[keep]
            # A left-censored stint (date_added NaT) means "already a member when
            # our observation window opened" — NOT "a member since the dawn of
            # the panel". Clamping the open end to the index's valid-from date is
            # what stops an index we can only see from 2018 (the S&P 600) from
            # silently back-projecting today's members across 2010-2017, which is
            # precisely the survivorship bias this table exists to remove.
            df = df.assign(date_added=add.fillna(vf))
        return cls(df.reset_index(drop=True), name=name)

    def apply(self, panel: pd.DataFrame) -> pd.DataFrame:
        """Mask a ``date × name`` panel to point-in-time membership (else NaN)."""
        mask = self.membership_mask(panel.index, panel.columns)
        return panel.where(mask)

    @classmethod
    def from_constituents_csv(cls, path: str, tickers=None) -> "Universe":
        """Build from the S&P constituents file (Symbol, Date added).

        Current members only, so ``date_removed`` is always NaT — this captures
        inclusion look-ahead exactly but NOT survivorship (removed names are
        absent from the file). That limitation is the project-13 finding.
        """
        cons = pd.read_csv(path)
        df = cons.rename(columns={"Symbol": "ticker", "Date added": "date_added"})
        df = df[["ticker", "date_added"]].copy()
        if tickers is not None:
            df = df[df["ticker"].isin(list(tickers))]
        df["date_removed"] = pd.NaT
        return cls(df.reset_index(drop=True))


# ----------------------------------------------------------------------------
# Delisting returns
# ----------------------------------------------------------------------------
# What a name earns on the way out. Free price data simply stops when a stock
# stops trading, which silently records a delisting as "no return" — the single
# most optimistic assumption available. CRSP's performance-delisting return
# averages roughly −30%; without it, the honest move is to treat the number as a
# *parameter* and report every downstream statistic as an interval across these
# scenarios rather than a point estimate that hides the assumption.
#
# The exit class matters as much as the number. An acquisition realises close to
# the deal price, which the final close already reflects → ~0 abnormal return.
# Applying −30% to every exit is as wrong as applying 0%, just in the other
# direction; most index exits are ordinary rebalances where the stock keeps
# trading and deserves no terminal return at all.
DELISTING_SCENARIOS = {
    "optimistic":  {"acquired": 0.0, "distress": 0.0,   "unknown": 0.0},
    "base":        {"acquired": 0.0, "distress": -0.30, "unknown": -0.30},
    "pessimistic": {"acquired": 0.0, "distress": -1.00, "unknown": -1.00},
}


def terminal_exits(prices: pd.DataFrame, exits: pd.DataFrame,
                   grace_days: int = 10) -> pd.DataFrame:
    """Which index exits end in a *real delisting* rather than a rebalance.

    Two independent questions, which it is easy and costly to conflate:

    * **Did the stock stop trading?** — its price series ends well before the
      panel does. This is what earns a delisting return, and it is true whether
      the stock died the week it left the index or five years later.
    * **Did it stop trading *because* of the event the change log describes?** —
      only if the two dates roughly coincide. A name that left the index in 2013
      and was acquired in 2019 did not leave *because* it was acquired, so the
      2013 reason code must not be used to price its 2019 exit.

    Requiring both at once (the earlier behaviour) silently discarded real
    delistings that happened to occur long after the index exit.
    """
    rows = []
    last_valid = {c: prices[c].last_valid_index() for c in prices.columns}
    panel_end = prices.index.max()
    cutoff = panel_end - pd.Timedelta(days=grace_days)
    for _, r in exits.iterrows():
        t = r["ticker"]
        if t not in prices.columns:
            continue
        last = last_valid.get(t)
        if last is None or pd.isna(last):
            continue
        removed = pd.Timestamp(r["date_removed"])
        stopped = last < cutoff                       # the series really ends
        attributable = abs((last - removed).days) <= grace_days
        rows.append({
            "ticker": t, "date_removed": removed, "last_price_date": last,
            # the change log's reason only applies when the dates coincide
            "exit_class": (r.get("exit_class", "unknown") if attributable
                           else "unknown"),
            "attributable": bool(attributable),
            "terminal": bool(stopped),
        })
    out = pd.DataFrame(rows)
    # one row per ticker: a name with several stints delists at most once
    if len(out):
        out = (out.sort_values(["ticker", "date_removed"])
                  .drop_duplicates("ticker", keep="last").reset_index(drop=True))
    return out


def apply_delisting_returns(log_ret: pd.DataFrame, terminal: pd.DataFrame,
                            scenario: str = "base") -> pd.DataFrame:
    """Stamp a terminal log-return on each genuinely delisted name.

    The return is written on the first panel date *after* the name's last price,
    so a book still holding it takes the hit — which is the whole point: a
    strategy that loads up on names about to die should be charged for it.
    """
    if scenario not in DELISTING_SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}; "
                         f"have {sorted(DELISTING_SCENARIOS)}")
    table = DELISTING_SCENARIOS[scenario]
    out = log_ret.copy()
    idx = out.index
    for _, r in terminal[terminal.get("terminal", True)].iterrows():
        t = r["ticker"]
        if t not in out.columns:
            continue
        simple = table.get(str(r.get("exit_class", "unknown")), table["unknown"])
        if simple == 0.0:
            continue
        pos = idx.searchsorted(pd.Timestamp(r["last_price_date"]), side="right")
        if pos >= len(idx):
            continue
        # -100% is a log return of -inf; floor it at a survivable but brutal level
        lr = np.log1p(simple) if simple > -1.0 else np.log(1e-4)
        out.iloc[pos, out.columns.get_loc(t)] = lr
    return out


# ----------------------------------------------------------------------------
# Liquidity screen — part of the universe definition, not a cleaning step
# ----------------------------------------------------------------------------
MIN_PRICE = 5.0
MIN_ADV = 2_000_000.0        # the floor the quadratic impact model can honour


def liquidity_mask(prices: pd.DataFrame, adv: pd.DataFrame, *,
                   min_price: float = MIN_PRICE,
                   min_adv: float = MIN_ADV) -> pd.DataFrame:
    """Boolean ``date × name``: True where a name is liquid enough to trade.

    Index membership alone is not a tradable universe. The quadratic impact term
    ``k_i = base / ADV_i`` diverges as ADV → 0, so one name with a few hundred
    thousand dollars of ADV acquires an impact coefficient three orders of
    magnitude above a mega-cap's and dominates the cost of the entire book —
    which reads as a finding about small-cap costs and is really an unscreened
    universe meeting a model that assumes screening.

    Both criteria are point-in-time from trailing data (``adv`` is already a
    rolling mean, ``prices`` is that date's close), so a name enters and leaves
    as its own liquidity changes. No shift is applied: the *signal* carries the
    execution lag, and double-lagging the screen would understate the universe.
    """
    return (prices >= min_price) & (adv >= min_adv)


def tradable_mask(prices: pd.DataFrame, adv: pd.DataFrame,
                  membership: pd.DataFrame, **kw) -> pd.DataFrame:
    """Index membership ∧ liquidity — the universe a book may actually hold."""
    liq = liquidity_mask(prices, adv, **kw)
    return membership.reindex_like(liq).fillna(False) & liq


# ----------------------------------------------------------------------------
# Data-quality checks (used as tests and by the L6 monitor)
# ----------------------------------------------------------------------------
def staleness_report(prices: pd.DataFrame, max_repeat: int = 5) -> pd.DataFrame:
    """Longest run of identical consecutive prices per name (stale-quote detector)."""
    out = {}
    for c in prices.columns:
        s = prices[c].dropna()
        if s.empty:
            continue
        same = (s.diff() == 0)
        run = longest = 0
        for v in same:
            run = run + 1 if v else 0
            longest = max(longest, run)
        out[c] = longest
    r = pd.Series(out, name="max_repeat").sort_values(ascending=False)
    return r[r >= max_repeat].to_frame()


def coverage_report(panel: pd.DataFrame) -> pd.Series:
    """Per-date count of non-NaN names — the cross-section actually available."""
    return panel.notna().sum(axis=1)


__all__ = ["DatasetSpec", "DataRegistry", "Universe",
           "DELISTING_SCENARIOS", "terminal_exits", "apply_delisting_returns",
           "liquidity_mask", "tradable_mask", "MIN_PRICE", "MIN_ADV",
           "staleness_report", "coverage_report"]
