"""Cross-validation that respects time — purging, embargo, and combinatorial paths.

:mod:`quantlib.validation` already supplies the freeze-date protocol, walk-forward
folds and the deflated Sharpe.  All three share a defect that only shows up on
overlapping labels: **a contiguous train/test split leaks**.  A 5-day forward
return computed on the last training day is realised inside the test block, so the
"out-of-sample" set was partly observable when the model was fit.  López de Prado's
fix is mechanical — *purge* every training observation whose label window overlaps
the test block, then *embargo* a further slice after it to kill serial correlation
that survives the purge.

What this module adds on top of that:

* :class:`PurgedSplit` — purge + embargo as a reusable primitive, expressed in
  integer positions so it works for any index.
* :class:`CombinatorialPurgedCV` — CPCV.  Rather than one train/test path, split
  the sample into ``n_groups`` blocks and use every combination of ``n_test`` of
  them as the test set.  Each group is then tested ``C(n_groups-1, n_test-1)``
  times, which stitches into that many *distinct* backtest paths — so the output
  is a **distribution** of Sharpe ratios instead of the single number a
  walk-forward gives, and the spread of that distribution is the honest measure of
  how much the result depends on where the folds happened to fall.
* :func:`effective_n_trials` — the deflated Sharpe's ``n_trials`` should count
  *independent* trials.  Twenty variations on momentum are not twenty trials; nor
  are they one.  Two estimators (correlation clustering, eigenvalue participation
  ratio) put a number on it.
* :func:`bootstrap_sharpe_ci` — a stationary-bootstrap confidence interval, which
  makes no normality claim and inherits the autocorrelation of the book.
* :func:`spa_test` — Hansen's Superior Predictive Ability test: does the *best* of
  a family beat the benchmark once the whole family's search is priced in?

A note on what CPCV can and cannot do.  Cross-validation is only informative about
something that is **fitted**.  A fixed signal has nothing to fit, so its test-block
returns are identical whichever fold they land in and every path is the same
series.  The fitted step in this harness is *selection* — choosing the best signal
from a family — which is precisely the step that overfits.  :func:`cpcv_selection`
therefore refits the choice on each training set and evaluates it on the held-out
blocks; that is where the path dispersion comes from.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm


# ----------------------------------------------------------------------------
# Purging and embargo
# ----------------------------------------------------------------------------
@dataclass
class PurgedSplit:
    """Train/test splitting with label-overlap purging and a post-test embargo.

    ``horizon`` is the label horizon in observations: an observation at ``t`` is
    assumed to be scored by returns over ``(t, t+horizon]``.  Any training
    observation whose label window reaches into the test block is dropped —
    without that, an overlapping label hands the model a piece of its own test
    set.  ``embargo`` (a fraction of the sample length) additionally drops
    training observations *just after* the test block, where serial correlation
    in returns would otherwise smuggle the same information back in.

    The asymmetry is deliberate and often gets implemented wrongly: the purge is
    needed on **both** sides of the test block (a label starting before it can end
    inside it), the embargo only **after** it (López de Prado, *Advances in
    Financial Machine Learning*, §7.4).
    """
    horizon: int = 5
    embargo: float = 0.01

    def embargo_n(self, n: int) -> int:
        return int(math.ceil(self.embargo * n))

    def train_positions(self, n: int, test_pos: np.ndarray) -> np.ndarray:
        """Training positions in ``range(n)`` left after purge + embargo."""
        test_pos = np.asarray(test_pos, dtype=int)
        keep = np.ones(n, dtype=bool)
        keep[test_pos] = False
        emb = self.embargo_n(n)
        # test blocks may be non-contiguous (CPCV picks several groups), so
        # purge/embargo each contiguous run separately
        for lo, hi in _runs(test_pos):
            keep[max(0, lo - self.horizon):hi + 1] = False        # purge
            keep[hi + 1:hi + 1 + emb] = False                     # embargo
        return np.flatnonzero(keep)

    def split(self, index, test_pos):
        """``(train_index, test_index)`` for one test block."""
        idx = pd.Index(index)
        tr = self.train_positions(len(idx), test_pos)
        return idx[tr], idx[np.asarray(test_pos, dtype=int)]


def _runs(pos: np.ndarray) -> list[tuple[int, int]]:
    """Contiguous ``[lo, hi]`` runs in a sorted array of integer positions."""
    if len(pos) == 0:
        return []
    p = np.sort(np.asarray(pos, dtype=int))
    brk = np.flatnonzero(np.diff(p) > 1)
    starts = np.concatenate([[0], brk + 1])
    ends = np.concatenate([brk, [len(p) - 1]])
    return [(int(p[s]), int(p[e])) for s, e in zip(starts, ends)]


# ----------------------------------------------------------------------------
# Combinatorial purged cross-validation
# ----------------------------------------------------------------------------
@dataclass
class CombinatorialPurgedCV:
    """CPCV: every choice of ``n_test`` of ``n_groups`` blocks as the test set.

    ``n_paths`` = ``C(n_groups-1, n_test-1)`` complete backtest paths are
    recoverable from the folds, because each group is held out in exactly that
    many splits.  Defaults (6 groups, 2 test) give 15 splits and 5 paths — enough
    dispersion to be informative without the combinatorial blow-up.
    """
    n_groups: int = 6
    n_test: int = 2
    horizon: int = 5
    embargo: float = 0.01

    def __post_init__(self):
        if not 1 <= self.n_test < self.n_groups:
            raise ValueError("need 1 <= n_test < n_groups")

    @property
    def n_splits(self) -> int:
        return math.comb(self.n_groups, self.n_test)

    @property
    def n_paths(self) -> int:
        return math.comb(self.n_groups - 1, self.n_test - 1)

    def groups(self, n: int) -> list[np.ndarray]:
        bounds = np.linspace(0, n, self.n_groups + 1).astype(int)
        return [np.arange(bounds[i], bounds[i + 1]) for i in range(self.n_groups)]

    def split(self, index):
        """Yield ``(train_index, test_index, test_groups)`` for every combination."""
        idx = pd.Index(index)
        n = len(idx)
        gs = self.groups(n)
        purger = PurgedSplit(horizon=self.horizon, embargo=self.embargo)
        for combo in itertools.combinations(range(self.n_groups), self.n_test):
            test_pos = np.concatenate([gs[g] for g in combo])
            tr = purger.train_positions(n, test_pos)
            yield idx[tr], idx[test_pos], combo


def cpcv_selection(perf: pd.DataFrame, cv: CombinatorialPurgedCV | None = None,
                   *, trading_days: int = 252) -> dict:
    """Refit the *selection* on each training set; stitch the held-out blocks
    into ``cv.n_paths`` full backtest paths.

    ``perf`` is ``T × N``: one column of per-period returns per configuration
    being chosen among.  On each split the in-sample-best configuration is picked
    and its **test-block** returns are recorded, so every path is a series of
    out-of-sample stretches produced by a rule that never saw them.

    The headline is the *dispersion* of the path Sharpes.  A single walk-forward
    reports one draw from this distribution and calls it the answer; here the
    fraction of paths that come out negative is a direct estimate of how often
    the selection rule would have failed.

    Returns ``{"paths", "path_sharpes", "sharpe_mean", "sharpe_std",
    "p_negative", "selected", "n_paths"}``.
    """
    cv = cv or CombinatorialPurgedCV()
    M = perf.dropna(how="any")
    if M.shape[1] < 2:
        raise ValueError("need at least 2 configurations to select among")
    idx = M.index
    n = len(idx)
    gs = cv.groups(n)
    pos_of = {d: i for i, d in enumerate(idx)}

    # group → list of (split_rank, chosen column); the j-th appearance of a group
    # feeds path j, which is what makes the paths distinct and complete
    per_group: dict[int, list] = {g: [] for g in range(cv.n_groups)}
    selected = []
    for train_idx, test_idx, combo in cv.split(idx):
        if len(train_idx) < 20:
            continue
        sr_tr = _sharpe_cols(M.loc[train_idx].to_numpy())
        if not np.isfinite(sr_tr).any():
            continue
        best = int(np.nanargmax(sr_tr))
        name = M.columns[best]
        selected.append({"test_groups": combo, "selected": name,
                         "train_sr": float(sr_tr[best])})
        for g in combo:
            per_group[g].append(name)

    n_paths = min(cv.n_paths, min((len(v) for v in per_group.values()), default=0))
    paths = {}
    for j in range(n_paths):
        seg = []
        for g in range(cv.n_groups):
            col = per_group[g][j]
            seg.append(M.iloc[gs[g]][col])
        paths[f"path_{j + 1}"] = pd.concat(seg).sort_index()
    P = pd.DataFrame(paths)

    srs = pd.Series({c: _sharpe(P[c]) * np.sqrt(trading_days) for c in P.columns})
    counts = pd.Series([s["selected"] for s in selected]).value_counts()
    return {"paths": P, "path_sharpes": srs,
            "sharpe_mean": float(srs.mean()) if len(srs) else np.nan,
            "sharpe_std": float(srs.std(ddof=1)) if len(srs) > 1 else np.nan,
            "p_negative": float((srs < 0).mean()) if len(srs) else np.nan,
            "selected": selected, "selection_counts": counts,
            "n_paths": int(len(srs))}


def pbo_cscv_purged(perf: pd.DataFrame, n_splits: int = 16, *, horizon: int = 5,
                    embargo: float = 0.01) -> dict:
    """:func:`quantlib.validation.pbo_cscv` with the leak closed.

    The original partitions rows into contiguous blocks and hands every row that
    is not in-sample to the out-of-sample set — including the rows straddling each
    boundary, whose labels span both.  Here the boundary rows are purged from the
    IS side and embargoed after, exactly as in :class:`PurgedSplit`, so the OOS
    ranking that PBO is built on is genuinely out of sample.

    Returns the same keys as the original plus ``"n_purged_mean"``.
    """
    M = perf.dropna(how="any")
    A = M.to_numpy()
    T, N = A.shape
    if N < 2:
        raise ValueError("need at least 2 configurations for PBO")
    S = min(n_splits - (n_splits % 2), T)
    bounds = np.linspace(0, T, S + 1).astype(int)
    blocks = [np.arange(bounds[i], bounds[i + 1]) for i in range(S)]
    purger = PurgedSplit(horizon=horizon, embargo=embargo)

    logits, ranks, purged = [], [], []
    for is_sel in itertools.combinations(range(S), S // 2):
        oos_rows = np.concatenate([blocks[b] for b in range(S) if b not in is_sel])
        # the IS set is what a searcher would have fit on: purge it against OOS
        is_rows = purger.train_positions(T, oos_rows)
        raw_is = np.concatenate([blocks[b] for b in is_sel])
        purged.append(len(raw_is) - len(is_rows))
        if len(is_rows) < 10 or len(oos_rows) < 10:
            continue
        sr_is = _sharpe_cols(A[is_rows])
        sr_oos = _sharpe_cols(A[oos_rows])
        if not np.isfinite(sr_is).any():
            continue
        n_star = int(np.nanargmax(sr_is))
        w = pd.Series(sr_oos).rank(pct=True).to_numpy()[n_star]
        w = min(max(w, 1.0 / (N + 1)), 1.0 - 1.0 / (N + 1))
        logits.append(float(np.log(w / (1.0 - w))))
        ranks.append(float(w))
    logits = np.asarray(logits)
    return {"pbo": float((logits <= 0).mean()) if len(logits) else np.nan,
            "logits": logits, "oos_ranks": np.asarray(ranks),
            "n_combinations": len(logits),
            "n_purged_mean": float(np.mean(purged)) if purged else 0.0}


# ----------------------------------------------------------------------------
# How many trials were really run?
# ----------------------------------------------------------------------------
def effective_n_trials(perf: pd.DataFrame, *, method: str = "cluster",
                       threshold: float = 0.7) -> float:
    """Number of *independent* trials among correlated configurations.

    The deflated Sharpe deflates by the count of configurations tried, which is
    right only if they are independent.  Five variants of momentum correlated at
    0.95 are close to one trial; charging five over-deflates and charging one
    under-deflates.  Both estimators below return something between 1 and N:

    ``"cluster"``
        Single-linkage clustering on ``1 - |corr|``: configurations joined at
        ``|corr| >= threshold`` count once.  Interpretable, and matches how a
        researcher would group their own attempts by family.
    ``"participation"``
        ``(Σλ)² / Σλ²`` of the correlation eigenvalue spectrum — the same
        participation ratio used for effective breadth.  Continuous, so it
        degrades gracefully instead of jumping when a correlation crosses a line.

    Report both: a large gap between them means the family structure is
    ambiguous, which is itself worth knowing before quoting a DSR.
    """
    M = perf.dropna(how="any")
    N = M.shape[1]
    if N < 2:
        return float(N)
    C = np.corrcoef(M.to_numpy(), rowvar=False)
    C = np.nan_to_num(C, nan=0.0)
    if method == "participation":
        lam = np.linalg.eigvalsh(C)
        lam = lam[lam > 1e-12]
        return float(lam.sum() ** 2 / (lam ** 2).sum())
    if method != "cluster":
        raise ValueError(f"unknown method {method!r}")
    # union-find over the |corr| >= threshold graph
    parent = list(range(N))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i in range(N):
        for j in range(i + 1, N):
            if abs(C[i, j]) >= threshold:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[ri] = rj
    return float(len({find(i) for i in range(N)}))


# ----------------------------------------------------------------------------
# Stationary bootstrap
# ----------------------------------------------------------------------------
def _stationary_indices(n: int, block: float, rng) -> np.ndarray:
    """One stationary-bootstrap resample of ``range(n)`` (Politis & Romano)."""
    p = 1.0 / max(block, 1.0)
    out = np.empty(n, dtype=int)
    i = rng.integers(n)
    for t in range(n):
        out[t] = i
        i = rng.integers(n) if rng.random() < p else (i + 1) % n
    return out


def _sharpe(x) -> float:
    a = np.asarray(x, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) < 2:
        return np.nan
    sd = a.std(ddof=1)
    return float(a.mean() / sd) if sd > 0 else np.nan


def _sharpe_cols(mat: np.ndarray) -> np.ndarray:
    mu = mat.mean(axis=0)
    sd = mat.std(axis=0, ddof=1)
    sd = np.where(sd == 0, np.nan, sd)
    return mu / sd


def bootstrap_sharpe_ci(returns, *, n_boot: int = 2000, block: float = 10.0,
                        alpha: float = 0.05, trading_days: int = 252,
                        seed: int = 0) -> dict:
    """Stationary-bootstrap confidence interval for the annualised Sharpe.

    The analytic PSR standard error assumes i.i.d. returns and corrects for skew
    and kurtosis only to third order.  A book rebalanced weekly is autocorrelated
    by construction, so resampling in blocks — geometric block lengths of mean
    ``block``, which keeps the resample stationary — is the more honest interval.
    Reported alongside the PSR rather than instead of it: when they disagree, the
    disagreement is the finding.
    """
    r = pd.Series(returns).dropna().to_numpy(float)
    if len(r) < 20:
        return {"sharpe": np.nan, "lo": np.nan, "hi": np.nan,
                "p_positive": np.nan, "n_boot": 0}
    rng = np.random.default_rng(seed)
    scale = np.sqrt(trading_days)
    draws = np.array([_sharpe(r[_stationary_indices(len(r), block, rng)])
                      for _ in range(n_boot)]) * scale
    draws = draws[np.isfinite(draws)]
    return {"sharpe": _sharpe(r) * scale,
            "lo": float(np.quantile(draws, alpha / 2)),
            "hi": float(np.quantile(draws, 1 - alpha / 2)),
            "p_positive": float((draws > 0).mean()),
            "n_boot": int(len(draws))}


# ----------------------------------------------------------------------------
# Hansen's Superior Predictive Ability test
# ----------------------------------------------------------------------------
def spa_test(perf: pd.DataFrame, benchmark=None, *, n_boot: int = 1000,
             block: float = 10.0, seed: int = 0) -> dict:
    """Hansen (2005) SPA: is the *best* of a family better than the benchmark?

    ``perf`` is ``T × K`` per-period returns for the candidate configurations;
    ``benchmark`` is a series (default: zero, i.e. "does anything here make
    money?").  The null is that no candidate beats the benchmark, and the test
    statistic is the studentised maximum of the mean out-performances, so a large
    family has to clear a higher bar — the multiple-comparison correction is built
    into the null distribution rather than bolted on.

    Hansen's improvement over White's Reality Check is the recentring: candidates
    with badly negative mean out-performance are recentred to zero rather than to
    their own mean, so a pile of hopeless variants no longer *lowers* the
    threshold and makes the survivor look significant.  Both p-values are
    returned; ``p_spa < p_rc`` is the size of that effect on this family.

    Returns ``{"t_spa", "p_spa", "p_rc", "best", "t_stats", "n_boot"}``.
    """
    M = perf.dropna(how="any")
    if benchmark is not None:
        b = pd.Series(benchmark).reindex(M.index)
        M = M.sub(b, axis=0).dropna(how="any")
    D = M.to_numpy(float)
    T, K = D.shape
    if T < 20 or K < 1:
        return {"t_spa": np.nan, "p_spa": np.nan, "p_rc": np.nan,
                "best": None, "t_stats": pd.Series(dtype=float), "n_boot": 0}

    dbar = D.mean(axis=0)
    rng = np.random.default_rng(seed)
    boots = np.empty((n_boot, K))
    for i in range(n_boot):
        boots[i] = D[_stationary_indices(T, block, rng)].mean(axis=0)
    # bootstrap std of sqrt(T)*dbar — the studentiser, valid under dependence
    omega = np.sqrt(T) * boots.std(axis=0, ddof=1)
    omega = np.where(omega <= 0, np.nan, omega)

    t = np.sqrt(T) * dbar / omega
    t_spa = float(max(0.0, np.nanmax(t)))

    # Hansen's consistent recentring threshold
    A = omega / np.sqrt(T) * np.sqrt(2.0 * np.log(max(np.log(T), 1.0001)))
    keep = dbar >= -A                       # only "not hopeless" candidates recentre
    centre_spa = np.where(keep, dbar, 0.0)
    stats_spa, stats_rc = np.empty(n_boot), np.empty(n_boot)
    for i in range(n_boot):
        z = np.sqrt(T) * (boots[i] - centre_spa) / omega
        stats_spa[i] = max(0.0, np.nanmax(z))
        z_rc = np.sqrt(T) * (boots[i] - dbar) / omega
        stats_rc[i] = max(0.0, np.nanmax(z_rc))
    return {"t_spa": t_spa,
            "p_spa": float((stats_spa >= t_spa).mean()),
            "p_rc": float((stats_rc >= t_spa).mean()),
            "best": str(M.columns[int(np.nanargmax(t))]),
            "t_stats": pd.Series(t, index=M.columns),
            "n_recentred": int((~keep).sum()),
            "n_boot": n_boot}


def min_track_record_length(sr: float, *, target: float = 0.0, skew: float = 0.0,
                            kurt: float = 3.0, confidence: float = 0.95) -> float:
    """Observations needed for a per-period Sharpe to clear ``target`` at
    ``confidence``.

    The inverse of the PSR, and the more useful direction to read it: instead of
    "this track record is not yet significant", it says *how much longer it would
    have to be*.  Returns ``inf`` when ``sr <= target`` — no amount of the same
    performance will get there.
    """
    if not np.isfinite(sr) or sr <= target:
        return np.inf
    z = norm.ppf(confidence)
    adj = max(1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr ** 2, 1e-12)
    return float(1.0 + adj * (z / (sr - target)) ** 2)


__all__ = ["PurgedSplit", "CombinatorialPurgedCV", "cpcv_selection",
           "pbo_cscv_purged", "effective_n_trials", "bootstrap_sharpe_ci",
           "spa_test", "min_track_record_length"]
