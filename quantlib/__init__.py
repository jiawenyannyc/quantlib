"""quantlib — shared research library for the portfolio-construction projects.

Canonical, project-independent implementations of:
  metrics   : annualization, drawdown, performance packaging
  engines   : portfolio backtest engines (fixed-frequency, partial adjustment,
              cost-penalised QP) with the spread + quadratic-impact cost model
  decay     : forward-IC curves and floor+transient decay fits
  weights   : cross-sectional standardisation, composite construction,
              certainty (IR) and decay-discount weighting
  simulate  : linear-quadratic simulation lab (OU factor alphas, closed-form
              Garleanu-Pedersen / myopic / Markowitz policies, MPC)
  covariance: daily-return covariance estimators behind one interface
              (sample, EWMA, Ledoit-Wolf, OAS) for benchmarking and reuse
  riskmodel : Barra-style structural factor risk model Sigma = B F B' + Delta,
              the canonical covariance source (exposures, factor & specific
              returns, factor covariance) for attribution and shadow prices
  attribution: realised return & ex-ante risk attribution against the factor
              risk model (factor vs specific P&L, %-variance, per-signal),
              exact by the r = B f + eps identity
  capacity  : strategy capacity curves — net alpha/Sharpe vs GMV under the cost
              model, break-even & half-capacity ceilings, impact-exponent stress
  validation: anti-overfit harness — freeze-date split, walk-forward folds,
              probabilistic & deflated Sharpe ratio, PBO via CSCV
  shadow    : constraint shadow prices — single-period MV solve returning
              weights + per-constraint duals (marginal cost of neutrality),
              Grinold alpha, neutrality frontier, finite-difference validation
  optimize  : composable portfolio-optimization layer — one feasible set, many
              objectives (MeanVariance / MinVariance / MaxSharpe tangency /
              MeanCVaR tail-risk) × a reusable ConstraintSet (long-only vs
              long-short, dollar-neutral vs beta-target, 130/30, hard-vs-soft
              factor neutrality, turnover budgets); every constraint self-names
              so its shadow price survives to Solution.duals under any objective
  regime    : from-scratch Gaussian HMM (Baum-Welch, causal filter vs smoother,
              Viterbi) + RegimeModel with vol-ordered labels for regime-
              conditional construction — no hmmlearn / scikit-learn
  execution : backtest/paper parity — one Strategy.target_weights path, swappable
              DataSource + Broker (SimulatedBroker / env-key PaperBroker),
              RiskGate, Executor, parity_report
  features  : declarative SignalSpec (versioned, hypothesis-required, author-
              tagged human/AI) + point-in-time FeatureStore — the input layer of
              the alpha-research engine
  research  : the alpha-research harness — evaluate_signal → SignalReport (wraps
              decay/engines/capacity/riskmodel/validation into one verdict),
              evaluate_events for episodic (filing/insider) signals, factor-neutral
              & orthogonality diagnostics, a TrialsLedger that deflates the Sharpe
              for the true number of trials, and a frozen-holdout gate
              (final_evaluation) sealing out-of-sample
  edgar     : SEC EDGAR client (rate-limited, cached, full filing history) +
              10-K/10-Q section extraction (Item 1A / MD&A) for text-alpha signals
  data      : L0 data platform — DataRegistry (one load(name, asof) with vintage/
              lineage/caveats) + point-in-time Universe (index membership masking:
              is_member/active/membership_mask/apply) + data-quality checks
  construction: L3 canonical book builder — BookConfig (versioned JSON artifact +
              fingerprint) + BookBuilder (composite → Grinold alpha → constrained
              MV on the P05 Σ → optional causal regime de-risk → daily weights),
              book_net_returns / book_summary under the house cost model
  reporting : signal report cards — signal_report_card renders a one-page PNG
              (raw vs factor-neutral cumulative return + drawdown + capacity +
              a grouped metrics table) and record_evaluation archives each
              evaluation (report.json/curves.parquet/card.png) with a browsable
              reports_index.csv keyed by spec fingerprint
  risk      : L4 independent read-only risk view — RiskReport (ex-ante vol,
              factor exposures, factor/specific %-variance, concentration,
              days-to-liquidate, parametric factor shocks, crisis replays) +
              LimitSet (limits-as-data, shared with execution.RiskGate) + a causal
              DrawdownPolicy; consumes weights, never generates them

Projects keep their own config and thin adapter modules that call into here
with explicit parameters.  All functions are pure(ish): no module-level state,
no global config imports.
"""

__version__ = "0.1.0"
