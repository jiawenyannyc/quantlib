# quantlib

A from-scratch Python research library for systematic equity portfolio construction —
signal evaluation, factor risk modeling, portfolio optimization, backtesting, and
execution — built as the shared engine behind a series of portfolio-construction
research projects.

Nothing here wraps `zipline`, `pyfolio`, `hmmlearn`, or `scikit-learn`. The factor
risk model, the Gaussian HMM regime detector, the backtest engines, and the
optimizers are all implemented directly against `numpy` / `scipy` / `cvxpy`, so the
math is auditable line by line instead of hidden behind a framework.

## What it does

`quantlib` covers the full loop a systematic long-short (or long-only) equity
strategy needs, end to end:

1. **Ingest & version signals** — point-in-time feature store, declarative signal
   specs with hypotheses and authorship tags.
2. **Evaluate signals honestly** — decay curves, capacity curves, factor-neutral
   attribution, walk-forward validation, deflated Sharpe, and a trials ledger so
   Sharpe ratios get penalized for the number of ideas actually tried.
3. **Build portfolios** — composite alpha construction, a Barra-style structural
   factor risk model, and a constraint-set-based optimization layer (mean-variance,
   min-variance, max-Sharpe, mean-CVaR) with long-only/long-short, dollar-neutral,
   130/30, and turnover-budget constraints.
4. **Backtest with real frictions** — fixed-frequency, partial-adjustment, and
   cost-penalized QP engines under a spread + quadratic-impact cost model.
5. **Check the portfolio, not just the alpha** — independent, read-only risk
   reporting (ex-ante vol, factor exposures, concentration, days-to-liquidate,
   factor shocks, crisis replays) and a shadow-price view of what every
   constraint is costing.
6. **Go live** — a backtest/paper-trading parity layer (one `Strategy` interface,
   swappable simulated or real broker) plus IBKR/Futu broker adapters.

## Structure

```
quantlib/
├── metrics.py        # annualization, drawdown, performance packaging
├── engines.py         # portfolio backtest engines + cost model
├── decay.py            # forward-IC curves, floor+transient decay fits
├── weights.py          # cross-sectional standardization, composite construction
├── simulate.py         # linear-quadratic simulation lab (OU alphas, GP/myopic/Markowitz, MPC)
├── covariance.py        # sample / EWMA / Ledoit-Wolf / OAS covariance estimators
├── riskmodel.py          # Barra-style structural factor risk model (Sigma = B F B' + Delta)
├── attribution.py         # realised return & ex-ante risk attribution vs. the factor model
├── capacity.py            # strategy capacity curves, break-even & half-capacity ceilings
├── breakeven.py           # analytic decay-cost breakeven model
├── validation.py           # freeze-date split, walk-forward folds, PSR/DSR, PBO (CSCV)
├── crossval.py             # purged & embargoed cross-validation for overlapping labels
├── shadow.py               # constraint shadow prices, neutrality frontier
├── optimize.py             # composable objectives x reusable ConstraintSet
├── regime.py               # from-scratch Gaussian HMM + vol-ordered RegimeModel
├── execution.py             # backtest/paper parity: Strategy, Broker, RiskGate, Executor
├── features.py              # SignalSpec + point-in-time FeatureStore
├── research.py              # alpha-research harness: evaluate_signal -> SignalReport, TrialsLedger
├── alphas.py                # published alphas implemented from source papers
├── audit.py                 # "Seven Sins of Quant Investing" as executable checks
├── edgar.py                  # SEC EDGAR client + 10-K/10-Q section extraction
├── data.py                    # DataRegistry (point-in-time load) + Universe membership
├── datasets.py                 # canonical access to the shared research dataset cache
├── construction.py             # canonical book builder: composite -> alpha -> MV -> weights
├── reporting.py                 # one-page signal report cards (PNG) + evaluation archive
├── risk.py                      # independent read-only risk view + LimitSet + DrawdownPolicy
├── project.py                    # run_all.py boilerplate: seeding, manifests, summaries
└── brokers/
    └── futu.py                   # Futu broker adapter
```

Every function is pure(ish): no module-level state, no global config imports.
Projects built on top of `quantlib` keep their own config and thin adapter modules
that call into here with explicit parameters.

## Install

Requires Python >= 3.9.

```bash
git clone https://github.com/jiawenyannyc/quantlib.git
cd quantlib
pip install -e .
```

Core dependencies (numpy, pandas, scipy, cvxpy) are pulled in automatically.
Some modules have optional extras used only when you touch that area:
- `edgar.py` — `requests` for SEC EDGAR access
- `reporting.py` — `matplotlib` for report-card PNGs
- `brokers/futu.py` — the `futu-api` SDK for live/paper trading

## Quick start

Evaluate a signal end to end (decay, cost-aware backtest, factor attribution,
capacity, validation) with one call:

```python
from quantlib.research import evaluate_signal

report = evaluate_signal(
    signal=my_signal_df,       # date x ticker, point-in-time
    returns=my_returns_df,     # date x ticker forward returns
    universe=my_universe,      # quantlib.data.Universe
)
print(report.summary())
```

Build a constrained portfolio from a composite alpha and a factor risk model:

```python
from quantlib.optimize import MeanVariance, ConstraintSet
from quantlib.riskmodel import FactorRiskModel

risk_model = FactorRiskModel.fit(returns, exposures)
constraints = ConstraintSet.long_short(dollar_neutral=True, gross_leverage=2.0)
solution = MeanVariance(alpha, risk_model.covariance()).solve(constraints)

weights = solution.weights
duals = solution.duals  # shadow price of every binding constraint
```

Backtest a set of weights under the house cost model:

```python
from quantlib.engines import run_backtest

result = run_backtest(weights, prices, cost_model="quadratic_impact")
result.metrics()
```

## Testing

The test suite exercises every module against synthetic data — no network or
external data required:

```bash
pip install -r requirements-ci.txt
python -m pytest tests/
```

## Status

This is a research library, not a production trading system. It backs a series
of internal portfolio-construction research projects; interfaces may still shift
as new modules are added.
