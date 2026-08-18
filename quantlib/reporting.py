"""Signal report cards — render and archive one evaluation at a glance.

`quantlib.research` produces a scalar :class:`~quantlib.research.SignalReport`
plus (opt-in) a :class:`~quantlib.research.SignalArtifacts` carrying the equity
curves. This module turns that pair into:

* :func:`signal_report_card` — a one-page PNG: cumulative return **before vs after
  factor-neutralisation** on the same axes (does the edge survive residualising
  out the P05 style/industry factors, or was it a repackaged tilt?), an underwater
  drawdown panel, the capacity curve, and a grouped metrics table (IC/IR,
  max |corr|, #names, turnover, max drawdown, DSR, capacity …);
* :func:`record_evaluation` — the durable archive: per-fingerprint
  ``report.json`` + ``curves.parquet`` + ``card.png``, plus an appended,
  de-duplicated ``reports_index.csv`` you can sort to rank every signal ever run.

Deliberately decoupled: it takes duck-typed ``report``/``artifacts`` objects
(anything exposing the same attributes) and imports nothing from higher layers,
so any project can render a card without dragging in the whole research stack.
Matplotlib is imported lazily inside the plotting call.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd


# ----------------------------------------------------------------------------
# formatting helpers
# ----------------------------------------------------------------------------
def _finite(x) -> bool:
    return x is not None and not (isinstance(x, float) and not np.isfinite(x))


def _num(x, nd: int = 3) -> str:
    return f"{x:.{nd}f}" if _finite(x) else "n/a"


def _pct(x, nd: int = 1) -> str:
    return f"{x * 100:+.{nd}f}%" if _finite(x) else "n/a"


def _gmv(x) -> str:
    if not _finite(x):
        return "n/a"
    return f"${x / 1e6:.0f}M" if x < 1e9 else f"${x / 1e9:.1f}B"


def _g(report, attr, default=np.nan):
    return getattr(report, attr, default)


# ----------------------------------------------------------------------------
# metrics table (grouped, ordered)
# ----------------------------------------------------------------------------
def _event_block(report) -> tuple[str, list[tuple[str, str]]]:
    """The EVENT-STUDY block: long-short CAR + per-quintile CAR at the horizon."""
    h = int(_g(report, "car_horizon_d", 0))
    rows = [("# events", _num(_g(report, "n_events"), 0)),
            (f"CAR L/S @{h}d", _pct(_g(report, "car_longshort")))]
    car_q = _g(report, "car_by_quintile", {}) or {}
    for b in sorted(car_q, key=lambda k: int(k)):
        rows.append((f"CAR Q{int(b) + 1} @{h}d", _pct(car_q[b])))
    return (f"EVENT STUDY (in-sample)", rows)


def _metrics_blocks(report) -> list[tuple[str, list[tuple[str, str]]]]:
    oos = (_num(_g(report, "net_sharpe_oos")) if _g(report, "oos_touched", False)
           else "(sealed)")
    ortho = _g(report, "orthogonality")
    who = _g(report, "closest_incumbent", "") or "—"
    is_event = _g(report, "mode", "panel") == "event"

    if is_event:
        info = _event_block(report)
        perf_title = "PERFORMANCE (calendar book, IS)"
    else:
        ic = (f"{_num(_g(report,'ic_mean_1d'))} / {_num(_g(report,'ic_mean_5d'))} / "
              f"{_num(_g(report,'ic_mean_21d'))}")
        info = ("INFORMATION (in-sample)", [
            ("IC 1d/5d/21d", ic),
            ("IC-IR 5d", _num(_g(report, "ic_ir_5d"))),
            ("IC floor", _num(_g(report, "ic_floor"))),
            ("half-life (wk)", _num(_g(report, "half_life_w"))),
        ])
        perf_title = "PERFORMANCE (net, in-sample)"
    return [
        info,
        (perf_title, [
            ("gross Sharpe", _num(_g(report, "gross_sharpe_is"))),
            ("net Sharpe", _num(_g(report, "net_sharpe_is"))),
            ("neutral Sharpe", _num(_g(report, "net_sharpe_neutral_is"))),
            ("net ann. return", _pct(_g(report, "net_ann_return_is"))),
            ("max drawdown", _pct(_g(report, "net_max_drawdown_is"))),
            ("OOS Sharpe", oos),
        ]),
        ("TRADING", [
            ("ann. turnover", _num(_g(report, "ann_turnover"), 1) + "x"),
            ("# names (median)", _num(_g(report, "n_names_median"), 0)),
            ("cost drag", _pct(_g(report, "ann_cost_drag"))),
        ]),
        ("ROBUSTNESS", [
            ("deflated Sharpe", _num(_g(report, "dsr"))),
            ("PSR > 0", _num(_g(report, "psr_vs_zero"))),
            ("selection bench.", _num(_g(report, "selection_benchmark_sr"))),
            ("trials", str(int(_g(report, "n_trials", 1)))),
            ("max |corr|", f"{_num(ortho)} ({who})"),
            ("matched baseline", _num(_g(report, "matched_baseline_sharpe"))),
        ]),
        ("CAPACITY", [
            ("break-even GMV", _gmv(_g(report, "break_even_gmv"))),
            ("half-cap GMV", _gmv(_g(report, "half_capacity_gmv"))),
            ("spread-dominated", "yes" if _g(report, "spread_dominated", False) else "no"),
        ]),
    ]


def _draw_metrics(ax, report) -> None:
    ax.axis("off")
    blocks = _metrics_blocks(report)
    # auto-fit vertical spacing so a metrics-heavy event card never overflows
    line_units = sum(1.65 + len(rows) for _, rows in blocks)
    dy = min(0.034, 0.98 / line_units)
    y = 1.0
    for header, rows in blocks:
        ax.text(0.0, y, header, fontsize=8.5, fontweight="bold",
                family="monospace", transform=ax.transAxes, va="top")
        y -= dy * 1.25
        for k, v in rows:
            ax.text(0.02, y, k, fontsize=8, family="monospace",
                    transform=ax.transAxes, va="top")
            ax.text(0.98, y, v, fontsize=8, family="monospace", ha="right",
                    transform=ax.transAxes, va="top")
            y -= dy
        y -= dy * 0.4


# ----------------------------------------------------------------------------
# left-column panels (panel vs event mode)
# ----------------------------------------------------------------------------
def _draw_panel_curves(ax_eq, ax_dd, report, artifacts) -> None:
    """Panel signal: raw-vs-factor-neutral cumulative return + underwater drawdown."""
    raw = artifacts.raw_equity
    ax_eq.plot((raw - 1.0) * 100.0, color="#1f4e79", lw=1.6, label="raw book")
    neut = getattr(artifacts, "neutral_equity", None)
    if neut is not None and len(neut):
        ax_eq.plot((neut - 1.0) * 100.0, color="#c0392b", lw=1.4,
                   label="factor-neutral (residualised)")
    ax_eq.axhline(0, color="0.6", lw=0.8)
    ax_eq.set_ylabel("cumulative net return (%)")
    ax_eq.legend(loc="upper right", fontsize=8, frameon=False)
    ax_eq.grid(alpha=0.25)
    ax_eq.set_title("Cumulative return — before vs after factor-neutralisation "
                    "(in-sample)", fontsize=9, loc="left", pad=6)

    dd = getattr(artifacts, "drawdown", None)
    if dd is not None and len(dd):
        ax_dd.fill_between(dd.index, dd.to_numpy() * 100.0, 0.0,
                           color="#c0392b", alpha=0.35)
    ax_dd.set_ylabel("drawdown (%)")
    ax_dd.grid(alpha=0.25)


def _draw_event_curves(ax_car, ax_book, report, artifacts) -> None:
    """Event signal: the event-study CAR fan (by quintile + long-short) and the
    calendar-time book below it."""
    import matplotlib.pyplot as plt

    car = artifacts.car_frame()
    x = car.index.to_numpy()
    qcols = [c for c in car.columns if c.startswith("Q")]
    cmap = plt.get_cmap("RdYlGn")
    for i, c in enumerate(qcols):
        frac = i / max(len(qcols) - 1, 1)
        ax_car.plot(x, car[c].to_numpy() * 100.0, color=cmap(frac), lw=1.3,
                    label=f"{c} (low)" if i == 0 else (f"{c} (high)"
                          if i == len(qcols) - 1 else c))
    if "long_short" in car.columns:
        ax_car.plot(x, car["long_short"].to_numpy() * 100.0, color="k", lw=2.2,
                    label="long−short")
    ax_car.axhline(0, color="0.6", lw=0.8)
    ax_car.set_ylabel("cumulative abnormal return (%)")
    ax_car.set_xlabel("trading days since filing")
    ax_car.legend(loc="upper left", fontsize=7.5, frameon=False, ncol=2)
    ax_car.grid(alpha=0.25)
    h = int(_g(report, "car_horizon_d", 0))
    ax_car.set_title(f"Event-study CAR by signal quintile, +1…+{h}d (in-sample)",
                     fontsize=9, loc="left", pad=6)

    raw = artifacts.raw_equity
    ax_book.plot((raw - 1.0) * 100.0, color="#1f4e79", lw=1.4,
                 label="calendar-time book")
    neut = getattr(artifacts, "neutral_equity", None)
    if neut is not None and len(neut):
        ax_book.plot((neut - 1.0) * 100.0, color="#c0392b", lw=1.2,
                     label="factor-neutral")
    ax_book.axhline(0, color="0.6", lw=0.8)
    ax_book.set_ylabel("calendar book (%)")
    ax_book.legend(loc="upper left", fontsize=7.5, frameon=False)
    ax_book.grid(alpha=0.25)


def _draw_capacity(ax_cap, report, artifacts) -> None:
    """Capacity curve (shared by both modes); graceful when no ADV was supplied."""
    cap = getattr(artifacts, "capacity_curve", None)
    if cap is None:
        ax_cap.axis("off")
        ax_cap.text(0.5, 0.5, "capacity curve unavailable (no ADV panel supplied)",
                    ha="center", va="center", fontsize=8.5, color="0.5",
                    style="italic", transform=ax_cap.transAxes)
        return
    col = "net_alpha" if "net_alpha" in cap.columns else cap.columns[0]
    ax_cap.semilogx(cap.index.to_numpy(), cap[col].to_numpy() * 1e4,
                    color="#1f4e79", marker="o", ms=3, lw=1.3)
    ax_cap.axhline(0, color="0.6", lw=0.8)
    be = _g(report, "break_even_gmv")
    if _finite(be):
        ax_cap.axvline(be, color="#c0392b", ls="--", lw=1.0,
                       label=f"break-even {_gmv(be)}")
        ax_cap.legend(loc="upper right", fontsize=7.5, frameon=False)
    ax_cap.set_ylabel("net alpha (bps/yr)")
    ax_cap.set_xlabel("GMV ($)")
    ax_cap.grid(alpha=0.25, which="both")


# ----------------------------------------------------------------------------
# the card
# ----------------------------------------------------------------------------
def signal_report_card(report, artifacts, path: str, *, title: str | None = None):
    """Render a one-page PNG report card for one signal evaluation.

    ``report`` is a :class:`SignalReport` (or anything exposing its attributes);
    ``artifacts`` is its :class:`SignalArtifacts` (equity curves). Returns ``path``.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    fig = plt.figure(figsize=(13, 7.2))
    gs = fig.add_gridspec(3, 2, width_ratios=[2.0, 1.15],
                          height_ratios=[3.0, 1.0, 1.6],
                          hspace=0.35, wspace=0.18,
                          left=0.08, right=0.97, top=0.86, bottom=0.08)
    ax_top = fig.add_subplot(gs[0, 0])
    ax_mid = fig.add_subplot(gs[1, 0])
    ax_cap = fig.add_subplot(gs[2, 0])
    ax_txt = fig.add_subplot(gs[:, 1])

    is_event = (_g(report, "mode", "panel") == "event"
                and getattr(artifacts, "car_by_bucket", None) is not None)
    if is_event:
        _draw_event_curves(ax_top, ax_mid, report, artifacts)
    else:
        _draw_panel_curves(ax_top, ax_mid, report, artifacts)
    _draw_capacity(ax_cap, report, artifacts)
    _draw_metrics(ax_txt, report)

    # --- title ---
    name = _g(report, "name", "signal")
    author = _g(report, "author", "?")
    fp = _g(report, "fingerprint", "")
    header = title or f"Signal report card — {name}   [{author}]   ({fp})"
    fig.suptitle(header, fontsize=12, fontweight="bold", x=0.06, ha="left", y=0.965)
    hyp = _g(report, "hypothesis", "")
    if hyp:
        fig.text(0.06, 0.915, hyp[:140] + ("…" if len(hyp) > 140 else ""),
                 fontsize=8, style="italic", color="0.35")

    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


# ----------------------------------------------------------------------------
# durable archive
# ----------------------------------------------------------------------------
_INDEX_COLS = ["ts_utc", "fingerprint", "name", "author", "mode",
               "n_events", "car_longshort",
               "net_sharpe_is", "net_sharpe_neutral_is", "net_max_drawdown_is",
               "ic_ir_5d", "orthogonality", "closest_incumbent",
               "ann_turnover", "n_names_median", "half_capacity_gmv",
               "dsr", "n_trials", "oos_touched"]


def _index_row(report) -> dict:
    row = {"ts_utc": datetime.now(timezone.utc).isoformat()}
    for c in _INDEX_COLS[1:]:
        row[c] = _g(report, c, None)
    return row


def record_evaluation(report, artifacts=None, directory: str = "results/reports",
                      *, make_card: bool = True) -> dict:
    """Archive one evaluation and update the browsable index.

    Writes ``<directory>/<fingerprint>/{report.json, curves.parquet,
    capacity.parquet, card.png}`` and upserts a row (keyed by fingerprint) into
    ``<directory>/reports_index.csv``. Returns the dict of written paths.
    """
    fp = _g(report, "fingerprint", "unknown")
    dest = os.path.join(directory, str(fp))
    os.makedirs(dest, exist_ok=True)
    paths = {}

    # scalar report
    rp = os.path.join(dest, "report.json")
    with open(rp, "w") as fh:
        json.dump(report.to_dict(), fh, indent=2, default=float)
    paths["report"] = rp

    # curves + capacity
    if artifacts is not None:
        frame = artifacts.to_frame()
        if not frame.empty:
            cp = os.path.join(dest, "curves.parquet")
            frame.to_parquet(cp)
            paths["curves"] = cp
        cap = getattr(artifacts, "capacity_curve", None)
        if cap is not None:
            capp = os.path.join(dest, "capacity.parquet")
            cap.to_parquet(capp)
            paths["capacity"] = capp
        car = artifacts.car_frame() if hasattr(artifacts, "car_frame") else None
        if car is not None:
            carp = os.path.join(dest, "car.parquet")
            car.to_parquet(carp)
            paths["car"] = carp
        if make_card:
            paths["card"] = signal_report_card(
                report, artifacts, os.path.join(dest, "card.png"))

    # index (upsert by fingerprint)
    idx_path = os.path.join(directory, "reports_index.csv")
    if os.path.exists(idx_path):
        idx = pd.read_csv(idx_path)
        idx = idx[idx["fingerprint"] != fp]
    else:
        idx = pd.DataFrame(columns=_INDEX_COLS)
    idx = pd.concat([idx, pd.DataFrame([_index_row(report)])], ignore_index=True)
    idx.to_csv(idx_path, index=False)
    paths["index"] = idx_path
    return paths


__all__ = ["signal_report_card", "record_evaluation"]
