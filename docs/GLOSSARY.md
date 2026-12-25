# Glossary

**Audience:** User

Plain-language definitions for the trading and forecasting terms you will see in mtdata docs and tool output. Each entry aims for **enough to follow the examples**, not a textbook — plus **where it shows up in mtdata**.

**Tip:** Skim [Basic trading concepts](#basic-trading-concepts-start-here) if you are new. Use the [quick find](#quick-find) table when a command or doc drops an acronym (BOCPD, Kelly, ADF, …).

**Related:** [README](../README.md) · [Sample trade](SAMPLE-TRADE.md) · [Forecasting](FORECAST.md) · [Docs index](README.md)

---

## Quick find

Jump straight to dense concepts that show up in tools and docs:

| Concept | Plain idea | Jump |
|---------|------------|------|
| **BOCPD** | “Did the market just change regime?” (change-point prob) | [BOCPD](#change-point-detection-bocpd) |
| **HMM / GMM / MS-AR / PELT** | Label or segment market “modes” | [HMM](#hidden-markov-model-hmm) · [GMM](#gaussian-mixture-gmm) · [MS-AR](#markov-switching-ar-ms-ar) · [PELT](#pelt-change-point-detection) |
| **Kelly** | How large a bet maximizes long-run growth (often use a fraction) | [Kelly](#kelly-criterion) |
| **Edge / EV** | Win-rate advantage vs dollar expectation | [Edge](#edge) · [EV](#ev-expected-value) |
| **VaR / CVaR** | Statistical loss thresholds for open risk | [VaR](#var-value-at-risk) · [CVaR](#cvar-conditional-var--expected-shortfall) |
| **EWMA / GARCH / HAR-RV** | How much price tends to move | [EWMA](#ewma-exponentially-weighted-moving-average) · [GARCH](#garch-generalized-autoregressive-conditional-heteroskedasticity) · [HAR-RV](#har-rv-heterogeneous-autoregressive-realized-volatility) |
| **p-value / overfitting** | Is a good test result more than luck? | [p-value](#p-value) · [Overfitting](#overfitting) |
| **Conformal intervals** | Ranges that are corrected by past forecast errors | [Conformal](#conformal-intervals) |
| **GBM / Monte Carlo** | Random simulated price paths | [Monte Carlo](#monte-carlo-simulation) · [GBM](#gbm-geometric-brownian-motion) |
| **ADF / KPSS** | Is the series stationary enough to model? | [Stationarity tests](#stationarity-tests-adf-kpss-phillipsperron) |
| **Granger / cointegration** | Predictive lead-lag vs shared long-run levels | [Granger](#granger-causality) · [Cointegration](#cointegration) |
| **POC / VAH / VAL** | Prices at which most of the volume traded | [Volume profile](#volume-profile-poc-vah-val) |
| **LTTB** | Downsample a series while keeping shape | [LTTB](#lttb-largest-triangle-three-buckets) |
| **Dry-run / guardrails** | Preview orders; cap symbols, size, and risk | [Dry-run](#dry-run) · [Guardrails](#trade-guardrails) |
| **Margin / leverage** | Collateral vs borrowed size | [Margin](#margin-and-leverage) |
| **Pending vs market** | Wait for a price vs trade now | [Market vs pending](#market-vs-pending-orders) |
| **Point vs pip** | Broker tick vs FX convention | [Point vs pip](#point-vs-pip) |
| **TOON / MCP** | Default CLI presentation; agent tool protocol | [TOON](#toon) · [MCP](#mcp-model-context-protocol) |
| **Heston / QuantLib** | Stochastic vol & option pricing | [Heston](#heston-model) · [QuantLib](#quantlib) |

---

## Basic trading concepts (start here)

If you are new to trading, this section is enough to follow the walkthroughs in this repo.

### Long vs Short
- **Long**: you profit if price goes **up** (buy now, sell later).
- **Short**: you profit if price goes **down** (sell now, buy back later).

### TP/SL (Take Profit / Stop Loss)
- **Take Profit (TP)**: close a position when price reaches your profit target.
- **Stop Loss (SL)**: close a position to cap the loss if price moves against you.

### Bid/Ask and Spread
- **Ask**: the price you pay to buy.
- **Bid**: the price you receive when you sell.
- **Spread**: `ask - bid` (a cost you pay to enter/exit). See also: [Spread](#spread).

### Pip (and Pipette)
- A **pip** is a standard unit of FX price movement (often `0.0001`, or `0.01` for JPY pairs). See also: [Pip](#pip).
- Some brokers quote an extra digit (“pipettes”): `1 pip = 10 pipettes`.

### Timeframe and Candles (Bars)
- A **timeframe** (e.g., `M5`, `H1`, `D1`) controls how data is grouped.
- A **candle/bar** summarizes that period (open/high/low/close and volume).

### Lot Size
Forex position sizes are often expressed in **lots** (see: [Lot Size](#lot-size)).

### Margin and leverage
- **Margin** is collateral set aside so you can hold a position larger than your cash.
- **Leverage** is how large that position can be relative to margin (for example 1:30).
- Higher leverage makes both gains and losses faster. Demo first.
- **Margin level** is equity divided by margin, in percent. When it falls to the level of the
  **margin call**, often 100%, your broker wants more money or smaller positions. At the
  **stop-out** level, often 50%, it closes positions itself.

**In mtdata:** `trade_account_info` shows how much you can still lose until the stop-out, in
`loss_to_stop_out`. See [TRADING_SAFETY.md](TRADING_SAFETY.md#account-and-journal-read-only).

See also: [Balance, equity, free margin](#balance-equity-and-free-margin).

### Balance, equity, and free margin
- **Balance**: cash result of *closed* trades.
- **Equity**: balance plus the floating profit or loss on *open* trades.
- **Free margin**: equity minus margin already in use — room for new positions.

Risk tools that say “% of equity” use the equity number, not the balance.

### Market vs pending orders
- **Market** (`BUY` / `SELL`): trade as soon as possible at the current bid or ask.
- **Pending**: wait until price reaches a level you chose.
  - **Limit**: buy cheaper than now, or sell richer than now.
  - **Stop**: buy if price breaks up, or sell if it breaks down.

### Point vs pip
A **point** is the broker’s smallest price increment (`symbols_describe` → `point`).
A **pip** is a *convention* (often 10 points on 5-digit FX quotes). Deviation and
many MT5 distances are in **points**. When a doc says “pips,” it is the human
unit; when a flag says points, it is the broker unit.

### Magic number
An integer stamp you put on orders so you can filter “this strategy’s trades”
later (`--magic`). It is a label, not a luck charm.

### Deviation (slippage tolerance)
On a market order, how many **points** the fill may differ from the quote you
saw. Larger deviation → more likely to fill in a fast market; smaller → more
likely to be rejected. Many brokers ignore it and fill at their own price
([more](TRADING_SAFETY.md#slippage)).

### GTC vs expiration
- **GTC** (“good till cancelled”): a pending order stays until you cancel it or
  it fills.
- **Expiration**: the pending order dies at a time you set, or with the trading
  day (`DAY`).

### Commission vs spread
The **spread** is the bid/ask gap — a cost you pay on every round trip.
A **commission** is an extra broker fee on top. Both matter for small targets.

---

## Core Concepts

### Time Series
A sequence of data points indexed by time. In trading, this is typically OHLCV data (Open, High, Low, Close, Volume) at regular intervals.

**Example:** 500 hourly candles of EURUSD form a time series.

### Horizon
How many bars into the future a forecast predicts. Unless you pass `--as-of` or a historical range, those bars start at the open of the current forming bar — not the next closed bar.

**Example:** `--horizon 12` with H1 timeframe means "predict the next 12 hours," including the hour that is still forming.

### Lookback
How many historical bars a model uses to make its prediction.

**Example:** `--lookback 500` tells the model to learn from the last 500 candles.

---

## Forecasting Methods

### Theta Method
A simple forecasting technique: a smoothed level, half of the long-term trend, and a daily pattern if the history shows one.

**When to use:** For volume and other data that repeat every day. For prices, the default `ensemble` is a little better.

**Example:**
```bash
mtdata-cli forecast_generate EURUSD --timeframe H1 --horizon 12 --method theta
```

### ARIMA (AutoRegressive Integrated Moving Average)
A classical statistical model that predicts future values based on:
- **AR (AutoRegressive):** Past values of the series
- **I (Integrated):** Differencing to make data stationary
- **MA (Moving Average):** Past forecast errors

**When to use:** Short-term forecasting when data shows clear autocorrelation patterns.

**Interpretation:** ARIMA works best on *stationary* data (constant mean/variance). Raw prices aren't stationary, but returns usually are.

### ETS (Error, Trend, Seasonality)
Exponential smoothing that weighs recent observations more heavily than older ones.

**When to use:** Data with clear seasonal patterns (e.g., higher volatility during market opens).

### Monte Carlo Simulation
Generates thousands of possible future price paths by randomly sampling from a model of returns (often GBM or a richer process). Essential for **ranges**, **barrier hit odds**, and risk sizing — not for a single “the” price.

**When to use:** Forecasts with `hmm_mc`, and barrier methods without exact formulas, such as `heston` or `bootstrap`.

**Example:**
```bash
mtdata-cli forecast_generate EURUSD --timeframe H1 --horizon 12 --method hmm_mc --ci-alpha 0.1
```

**Interpretation:** Percentile bands and hit rates across paths — not a guaranteed path.

### GBM (Geometric Brownian Motion)
A standard random-walk-with-drift model for prices: continuous paths, log-returns roughly normal, constant vol in the basic form. The default barrier method `mc_gbm_bb` and the forecast method `mc_gbm` use its exact formulas. The barrier method `mc_gbm` draws paths instead, and others add fat tails, jumps, or stochastic vol.

**Limitation:** Real markets jump, cluster volatility, and switch regimes — so treat GBM as a **baseline**, not truth.

**In mtdata:** `mc_gbm_bb` (barrier tools) and `mc_gbm`. See [BARRIER_FUNCTIONS.md](BARRIER_FUNCTIONS.md).

### Barrier methods (quick map)
| Method key | Plain idea |
|------------|------------|
| `mc_gbm_bb` | Constant volatility, **calculated exactly** (default) |
| `mc_gbm` | The same, simulated at bar closes |
| `hmm_mc` | Simulate paths that can **switch regimes** (HMM) |
| `garch` | Paths with **clustered** volatility |
| `heston` | **Stochastic volatility** (vol itself wanders) |
| `jump_diffusion` | Continuous moves **plus jumps** |
| `bootstrap` | Resample historical returns |
| `auto` / `ensemble` | Take the default or the best on recent bars / average several |

Defaults and when-to-use details: [BARRIER_FUNCTIONS.md](BARRIER_FUNCTIONS.md).

### Chronos / foundation models
**Foundation models** (Chronos, Timestral, TimesFM, …) learned from huge collections of series before, and forecast your symbol without further training. They are to numbers what large language models are to text.

**When to use:** For volume and for the size of bars, where they were clearly the best methods in our tests. On prices they were not better than repeating the last one. They need [one more installation and a download](forecast/METHODS.md#foundation-models-pretrained), and some licenses limit what you may do with them.

**Example:**
```bash
mtdata-cli forecast_generate EURUSD --timeframe H1 --horizon 24 --method chronos3 --target-spec column=tick_volume
```

**In mtdata:** `forecast_list_methods --json` shows what your install can run. See [FORECAST.md](FORECAST.md) and [forecast/METHODS.md](forecast/METHODS.md).

### Ensemble (forecast)
The average of several forecasts. The errors of the methods partly cancel out, so no single model owns the call.

**In mtdata:** the default method of `forecast_generate`; see [Ensemble](forecast/FORECAST_GENERATE.md#ensemble) for its settings.

---

## Uncertainty & Intervals

### Confidence Interval
A range around the forecast that shows how far off it may be. With a 90% range, nine out of ten
prices end inside. `forecast_generate` builds it from recent volatility and shows it with every
price forecast.

**Read more:** [How sure is a forecast?](forecast/UNCERTAINTY.md)

### Conformal Intervals
Ranges learned from the errors of past forecasts. `forecast_conformal_intervals` tests how many past
prices ended inside the usual range and corrects its width. That helps with methods that make unusually
large errors; for others, the range that comes with every forecast is at least as good.

**Read more:** [Did the range hold in the past?](forecast/UNCERTAINTY.md#did-the-range-hold-in-the-past-forecast_conformal_intervals)

**Example:**
```bash
mtdata-cli forecast_conformal_intervals EURUSD --timeframe H1 --method theta --horizon 12
```

---

## Regime Detection

### Regime
The current "behavior mode" of the market. Different regimes require different strategies.

**Common regimes:**
| Regime | Characteristics | Strategy Implication |
|--------|-----------------|---------------------|
| **Low Volatility / Ranging** | Price oscillates in a narrow band | Mean reversion works well |
| **Trending** | Price moves directionally | Trend-following works well |
| **High Volatility / Crisis** | Large, unpredictable swings | Reduce position sizes |

### Hidden Markov Model (HMM)
Assumes the market flips between a few **hidden states** you never observe directly. The implementation fits the selected one-dimensional target (returns by default, or price), then infers each state's mean, volatility, and transition probabilities.

**Friendly picture:** Like labeling weather as Calm / Stormy without a perfect sensor — you only see rain intensity, and the model estimates the label.

In `regime_detect`, `hmm` is a **Gaussian HMM**. Prefer [filtered inference](#filtered-vs-smoothed-inference) for live use; smoothed is retrospective. **`gmm` is not an HMM** (no transitions).

**Output:** State IDs (0, 1, …), probabilities, and per-state σ / μ — you name the states by reading those stats (the model will not say “bull”).

**Example:**
```bash
mtdata-cli regime_detect EURUSD --timeframe H1 --method hmm --params "n_states=2"
```

**Interpretation:**
- State 0: Low volatility (σ = 0.0003) → quiet / ranging
- State 1: High volatility (σ = 0.0008) → active / stressed

**In mtdata:** `regime_detect --method hmm`; barrier sim `hmm_mc`. See [forecast/REGIMES.md](forecast/REGIMES.md).

### Change-Point Detection (BOCPD)
**Bayesian Online Change-Point Detection** answers a simpler question than HMM: *“Did the market’s statistical behavior just change?”* — not *“which named regime are we in?”*

Think of it as a smoke alarm for structure: it raises a **transition probability** (0–1) that the recent bars no longer match the recent past (mean/vol shifts, breaks). High probability → stand down, shrink size, or retrain — not “buy” or “sell” by itself.

**Output (typical):** `latest_transition_probability`, `transition_summary.max_transition_probability`, change-point counts, and (at full detail) a series of probabilities.

**When to use:**
- Gate trades after a suspected breakout or news shock
- Invalidate stale forecasts when the series “feels different”
- Cross-check with PELT or HMM labels

**Example:**
```bash
mtdata-cli regime_detect EURUSD --timeframe H1 --method bocpd --threshold 0.5
```

Omit `--threshold` when you want automatic asset/timeframe calibration; a fixed number (including `0.5`) is treated as fixed.

**In mtdata:** `regime_detect --method bocpd`. Deep dive: [forecast/REGIMES.md](forecast/REGIMES.md).

### PELT (change-point detection)
**Pruned Exact Linear Time** segments a series at structural breaks (from the `ruptures` library). Unlike BOCPD’s online “probability right now,” PELT is often used to **cut history into regimes** for retrospective analysis.

**When to use:** Segment history before fitting forecasts; confirm breaks BOCPD flagged.

**Example:**
```bash
mtdata-cli regime_detect EURUSD --timeframe H1 --method pelt --params "model=rbf penalty=auto min_size=5"
```

**In mtdata:** `regime_detect --method pelt`. See [forecast/REGIMES.md](forecast/REGIMES.md).

### Markov-Switching AR (MS-AR)
Combines **regime switches** with an **autoregressive** model: each state has its own AR dynamics (how past returns map to the next bar), not only a mean/vol label.

**When to use:** When autocorrelation as well as volatility changes by regime; research-style workflows.

**Example:**
```bash
mtdata-cli regime_detect EURUSD --timeframe H1 --method ms_ar --params "n_states=2 order=1"
```

**In mtdata:** `regime_detect --method ms_ar`. Defaults to filtered inference (live-oriented); `inference=smoothed` is retrospective.

### Gaussian Mixture (GMM)
Soft clustering of the selected one-dimensional target (returns by default, or price) into Gaussian components **without** a Markov transition matrix. Volatility is each component's fitted sigma; it is not a separate input feature. Bars are assigned by similarity to the components, not by “how long we stay in a state.”

**Do not** read GMM output as an HMM filter — no persistence model is assumed.

**In mtdata:** `regime_detect --method gmm`.

### Clustering (regimes)
Distance-based grouping (e.g. K-means style) on return/volatility features. Descriptive exploration when parametric HMM/MS-AR fits are unstable.

**In mtdata:** `regime_detect --method clustering`.

### Filtered vs smoothed inference
| Mode | Uses data… | Good for |
|------|------------|----------|
| **Filtered** (default for HMM/MS-AR) | Up through each bar | Live / causal decisions |
| **Smoothed** | The whole analysis window, including later bars | Retrospective segmentation only |

Using smoothed probabilities for “what should I do *now*” leaks future information.

---

## Volatility

### Volatility
A measure of how much price typically moves. Higher volatility = larger price swings.

**Types:**
| Type | Definition |
|------|------------|
| **Realized** | How much price *did* move (historical) |
| **Forecasted** | How much we expect it *will* move |
| **Implied** | Market's expectation (from options prices) |

**Example:** How far may EURUSD move in the next 12 hours?
```bash
mtdata-cli forecast_volatility_estimate EURUSD --timeframe H1 --horizon 12
```

**Interpretation:** `expected_move: 0.0019` means that a normal move over the whole 12 hours is 19 pips, up or down. At a price of 1.17, that is 0.16% (`volatility_horizon_pct`). The default method gives recent bars more weight and allows for the time of day. See [forecast/VOLATILITY.md](forecast/VOLATILITY.md).

### EWMA (Exponentially Weighted Moving Average)
An average in which each older value counts a fixed percentage less. Applied to squared returns, it is a fast “how wild has it been lately?” gauge.

**Parameter:** `lambda_` is the weight of each older bar relative to the next one. Higher = slower and steadier; lower = reacts faster. The RiskMetrics standard for daily bars is **0.94**, and values from 0.94 to 0.96 also did best on daily bars in our tests. On shorter bars, mtdata's default of **0.98** did better.

**In mtdata:** `forecast_volatility_estimate --method ewma`. See [forecast/VOLATILITY.md](forecast/VOLATILITY.md).

### GARCH (Generalized Autoregressive Conditional Heteroskedasticity)
Models **volatility clustering** — quiet periods follow quiet periods, wild follows wild. Variants add fat tails (`garch_t`), asymmetry (`egarch`, `gjr_garch`), or long memory (`figarch`).

**When to use:** When you want a separate forecast for every coming bar, or simulated price paths. In our tests, `egarch` and `figarch` came close to the default volatility method, but were not better.

**In mtdata:** `forecast_volatility_estimate` GARCH family methods (need the `arch` package); barrier method `garch`. See [forecast/VOLATILITY.md](forecast/VOLATILITY.md).

### HAR-RV (Heterogeneous AutoRegressive Realized Volatility)
Mixes how much the price moved in the last hour, day, week and month to forecast how much it will move next. The idea: fast and slow traders react to different spans of time. *Realized* means measured with short bars, such as M5.

**When to use:** For horizons from an hour to a few days, if your broker has months of M5 history.

**In mtdata:** `forecast_volatility_estimate --method har_rv`. See [forecast/VOLATILITY.md](forecast/VOLATILITY.md).

---

## Barrier Analysis

### Barrier
A price level that triggers an event when touched:
- **Take Profit (TP):** Close position at profit target
- **Stop Loss (SL):** Close position to limit loss

### Triple-Barrier Labeling
A name for each past bar by what came first after it:
- **1:** the take-profit
- **-1:** the stop-loss
- **0:** neither within the time limit (horizon)

If one bar touches both levels, nobody knows which came first. The stop counts then, unless you choose otherwise with
`--same-bar-policy`.

**Use case:** A yardstick for your own entries, and what a model learns to predict. See
[What came after each past bar](forecast/UNCERTAINTY.md#what-came-after-each-past-bar).

---

## Barrier Optimization Objectives

When optimizing TP/SL levels, you must choose what to maximize. Each objective answers a different trading question.

### Edge
**What it measures:** How much more often a trade wins than it loses.

**Formula:** `Edge = P(TP first) - P(SL first)`

**Example:** Edge = 0.20 means TP-first probability exceeds SL-first probability by 20 percentage points. It is not a 20% return or a relative win-rate increase.

**Limitation:** Ignores how much you win and lose. A target nearer than the stop has a positive edge even if the trade loses money on average. Do not rank symbols or pairs by it; use `ev`.

---

### Kelly Criterion
**What it measures:** The stake size (as a **fraction of bankroll**) that maximizes long-run growth if your win odds and payoff ratio are correct.

**Intuition:** If you bet too small, you under-compound. If you bet too large, a string of losses can crush you. Kelly is the theoretical “sweet spot” — and it is **aggressive**.

**Limitation:** Wrong inputs → wrong size. Full Kelly has large drawdowns. Prefer fractional Kelly and hard risk caps (see guardrails).

**In the barrier search**, `kelly` is a **leverage**: the position value per unit of equity at which an account would grow fastest, if the model were right. It is the average result divided by the average squared result, and it always has the sign of `ev`. A value of 15 means a position worth 15 times your equity, not 15% at risk. Small errors in the assumed trend change it a lot, so do not size positions by it. `kelly_cond` leaves out trades that are closed at the horizon.

**When to use:** With `trade_risk_analyze --sizing '{"method":"kelly",...}'`, when you know your own win rate, average win and average loss.

**In mtdata:** `kelly` in `forecast_barrier_optimize`; `trade_risk_analyze` Kelly sizing; journal-derived win stats via `trade_journal_analyze`. See [TRADING_RISK.md](TRADING_RISK.md) and [BARRIER_FUNCTIONS.md](BARRIER_FUNCTIONS.md).

### Fixed-fraction sizing
Risk a **fixed percent of equity** per trade (e.g. 1% from entry to stop). Simpler and more common than full Kelly; often combined with a Kelly *cap*.

**In mtdata:** `trade_risk_analyze` accepts a nested fixed-fraction or Kelly `sizing` specification.

---

### EV (Expected Value)
**What it measures:** The average profit per trade, accounting for both probability and payoff size.

**In the barrier tools:** `ev` (search) and `ev_pct` (one pair) average over all trades: those that reach the target or the stop, and those closed when time runs out. The spread and all known costs are included. It is a calculated payoff, not observed trading performance.

**What it depends on:** `EV ≈ trend × average time in the trade − costs`. Without a trend, every pair of levels loses exactly the costs, which `ev_without_trend` shows. See [what decides whether a trade pays](BARRIER_FUNCTIONS.md#what-decides-whether-a-trade-pays).

**Example:** In `mode=pct`, EV = 0.15 means an average gain of 0.15% of the price per trade. In `pips` or `ticks` mode, EV uses those distance units.

`ev_cond` counts only trades that reach a level. It looks better than `ev` if the target is nearer than the stop.

[Trade ideas](TRADE_IDEAS.md) give no EV, because without a trend it is always minus the costs. They show
`cost_pct_of_risk`, the costs as a share of the loss at the stop, and `breakeven_win_rate`, how often the target has to
come first to pay them.

---

### EV Per Bar
**What it measures:** Expected value normalized by how long the trade takes.

**Formula:** `ev_per_bar = ev / mean_bars_in_trade`. Trades that reach no level count for the whole horizon.

**Example:** Setup A has EV=0.30 but takes 20 bars; Setup B has EV=0.15 but takes 5 bars. Setup B has higher EV per bar (0.03 vs 0.015).

**When to use:**
- When capital turnover matters (you want fast trades to reinvest)
- Comparing setups across different timeframes
- Scalping and high-frequency strategies

**Limitation:** Favors fast trades, which may have higher transaction costs.

---

### Prob Resolve
**What it measures:** The probability that the trade closes (hits either TP or SL) within the horizon.

**Formula:** `Prob_resolve = P(TP first) + P(SL first) = 1 - P(no hit)`

**Example:** Prob_resolve = 0.85 means 85% of trades close before the time limit.

**When to use:**
- When you want trades to actually complete
- Avoiding setups where most trades expire without hitting targets
- Day trading where you must close by end of session

**Limitation:** High resolve probability doesn't mean profitable—could resolve at a loss.

---

### Profit Factor
**What it measures:** Ratio of expected gains to expected losses.

**Formula:** `Profit_factor = (P(win) × TP) / (P(loss) × SL)`, after costs. Trades closed at the horizon are left out.

**Example:** Profit factor = 2.0 means you expect $2 in wins for every $1 in losses.

**When to use:**
- When you want a risk/reward focused metric
- Comparing profitability of different strategies
- Common in backtesting reports

**Interpretation:** Above 1, the trades that reach a level gain more than they lose. In a backtest of real trades that means a profit. In the barrier search it does not, because trades closed at the horizon are missing. There, look at `ev`.

---

### Min Loss Prob
**What it measures:** Minimizes the probability of losing (SL hit first).

**Formula:** Minimize `P(SL first)`

**Example:** Setup with min_loss_prob = 0.15 means only 15% chance of hitting stop loss.

**When to use:**
- Capital preservation is priority
- Conservative trading styles
- When you can't afford drawdowns (e.g., trading client money)

**Limitation:** May result in very small TP targets or trades that rarely resolve.

---

### Utility (Log Utility)
**What it measures:** Risk-adjusted expected value using logarithmic utility (diminishing returns on gains).

**Formula:** the average of `log(1 + result)` over all trades

**Example:** Log utility penalizes large losses more than it rewards equivalent gains.

**When to use:**
- Risk-averse traders
- When you want to avoid ruin (log utility naturally avoids bets that could wipe you out)
- Academic/theoretical contexts

**Interpretation:** Higher utility = better risk-adjusted outcome. Negative utility means the trade is worse than doing nothing.

---

## Objective Selection Guide

| Your Priority | Use Objective | Why |
|---------------|---------------|-----|
| Profit per trade | `ev` (default) | Accounts for odds, payoffs, costs and trades that run out of time |
| Fast trades | `ev_per_bar` | Profit per unit time |
| Risk-adjusted | `utility` | Penalizes large losses |
| Trade completion | `prob_resolve` | Trades that reach a level in time |
| Few stops | `min_loss_prob` | Smallest chance of a stop, whatever it costs |

Whatever you choose, the verdict of the search rests on `ev`.

---

## Backtesting Metrics

### MAE (Mean Absolute Error)
**What it measures:** Average size of forecast errors, ignoring direction.

**Formula:** `MAE = average(|actual - predicted|)`

**Example:** MAE = 0.0015 means forecasts are off by 0.15% on average.

**Interpretation:**
- Lower is better
- Easy to interpret (same units as forecast)
- Doesn't penalize large errors more than small ones

---

### RMSE (Root Mean Squared Error)
**What it measures:** Average size of forecast errors, penalizing large errors more.

**Formula:** `RMSE = sqrt(average((actual - predicted)²))`

**Example:** RMSE = 0.0020 with MAE = 0.0015 suggests some large outlier errors.

**Interpretation:**
- Lower is better
- Always ≥ MAE (equality means all errors are same size)
- RMSE much larger than MAE → outliers are a problem

---

### Directional Accuracy
**What it measures:** How often the price ended on the side of the last known price that
the forecast named: above or below.

**Example:** Directional accuracy = 0.58 means 58% of forecasts got the direction right.

**Interpretation:**
- Guessing gets about half of them right (0.50)
- A few forecasts prove little: 29 right out of 50 (0.58) leaves anything from 0.44 to 0.71
  open. [Backtests](forecast/BACKTESTING.md#read-the-answer) show this range.
- High directional accuracy with high MAE: right direction, wrong magnitude

---

### p-value
**Plain idea:** how often luck alone would give a result at least this good.

**Example:** a method made 3% smaller errors, with a p-value of 0.30. If it were no better
than the other one, luck would still give such a lead in 30% of tests. That proves nothing.

**In mtdata:** a method or a setting is called better only up to a p-value of 0.05. The more of
them you compare, the more likely one of them is lucky, so the p-value is raised for their number.

---

### Overfitting
**Plain idea:** settings that suit the past prices of a test by luck, and not those that follow.

The more settings you try, the better the best one looks, and the less that means.

**In mtdata:** the [search for forecast settings](forecast/TUNING.md) checks the best settings at
later test points, which the search did not see.

---

## Monte Carlo Simulation Terms

### n_sims (Number of Simulations)
How many random price paths to generate. More simulations = more stable results but slower.

**Guidelines:** Keep the default. The barrier tools use 10,000 paths for methods that simulate and state the error that is left. Their default method is calculated exactly and needs no paths.

---

### seed
Start of the random numbers that a simulation draws. The same seed repeats the same paths. Methods that are calculated exactly, such as the default of the barrier tools, do not use one.

**Example:** `--method bootstrap --params "seed=42"`

---

### Drift (μ)
The expected average change of the price per period, or trend. The barrier tools show the one they use (`trend.used_pct_per_bar`), the past one with its t-value, and the one that would just pay the costs. Pass your own as `mu`, an annual log return.

---

### Diffusion (σ)
The volatility component of price movement. Represents random fluctuation around the drift.

---

## Probability Terms

### prob_tp_first
Probability that take-profit is hit before stop-loss.

**Example:** prob_tp_first = 0.62 means that 62 of 100 such trades hit TP first, if the model is right.

---

### prob_sl_first
Probability that stop-loss is hit before take-profit.

**Example:** prob_sl_first = 0.28 means that 28 of 100 hit SL first.

---

### prob_no_hit
Probability that neither TP nor SL is hit within the horizon.

**Example:** prob_no_hit = 0.10 means that 10 of 100 trades are still open when time runs out.

**Important:** High prob_no_hit means your barriers may be too far or horizon too short.

---

### prob_resolve
Probability that the trade completes (hits TP or SL).

**Formula:** prob_resolve = prob_tp_first + prob_sl_first = 1 - prob_no_hit

---

## Grid Optimization Terms

### grid_style
How to generate the TP/SL combinations to test:

| Style | Description | Use When |
|-------|-------------|----------|
| `auto` (default) | `fixed` if you give a range, otherwise `volatility` | Almost always |
| `fixed` | Regular grid from min to max | You know the range to search |
| `volatility` | Scales barriers to current volatility | Adaptive to market conditions |
| `ratio` | Varies risk/reward ratios | You want specific RR profiles |
| `preset` | Pre-configured for trading styles | Quick setup for scalp/swing/position |

---

### refine
Two-stage optimization: coarse search, then fine search around the best result.

**Example:** `--params "refine=true refine_radius=0.3"` searches ±30% around the best initial candidate.

---

### top_k
Number of best candidates to return from optimization.

**Example:** `--top-k 5` returns the top 5 TP/SL combinations instead of just the best.

---

## Forecast Parameters

### Quantity
The target variable for a forecast: `price` (raw closing prices), `return` (log returns), or `volatility` (return standard deviation). Volatility estimators may calculate variance internally, but the public volatility fields report its square root. Most users want `price`; use `return` for stationarity or `volatility` for risk sizing.

### CI Alpha
The chance that a price ends outside the range. `--ci-alpha 0.1`, the default, gives a 90% range, `--ci-alpha 0.05` a 95% range, and `--ci-alpha 0` none.

### Library
Selects which forecasting backend to use: `native` (built-in), `statsforecast`, `sktime`, `mlforecast`, or `pretrained` (foundation models like Chronos).

### As-Of Date
The `--as-of` parameter lets you generate a retrospective forecast as if running at a past point in time. Useful for comparison and auditing.

---

## Signal Processing

### Denoising
Removing random fluctuations ("noise") to reveal the underlying trend ("signal").

**Trade-off:** More smoothing = clearer trend but more lag (delay).

**Common methods:**
| Method | Best For |
|--------|----------|
| `ema` | General smoothing |
| `median` | Spike removal |
| `kalman` | Adaptive filtering |
| `kalman_robust` | Adaptive filtering that down-weights spikes |
| `kama` | Adaptive moving average (fast in trends, slow in chop) |
| `supersmoother` | Low-lag causal smoother for bar data |
| `preaverage` | Microstructure noise on increments |
| `wavelet` | Frequency-based separation |

**Example:**
```bash
mtdata-cli data_fetch_candles EURUSD --timeframe H1 --limit 500 --denoise ema --denoise-params "alpha=0.2"
```

### Stationarity
A statistical property where mean and variance don't change over time. Many forecasting models assume stationarity.

**Problem:** Raw prices are *not* stationary (they wander and trend).
**Solution:** Often model **returns** (or other transforms) instead of raw price.

### Stationarity tests (ADF, KPSS, Phillips–Perron)
**Plain idea:** three homework-style tests that ask “is this series stable enough to model, or is it still wandering?”

Three classical checks for whether a series looks stationary enough to model:

| Test | Null hypothesis (plain English) | Rule of thumb |
|------|----------------------------------|---------------|
| **ADF** (Augmented Dickey–Fuller) | “There *is* a unit root” (non-stationary) | Reject null → evidence *for* stationarity |
| **PP** (Phillips–Perron) | Same idea as ADF, different correction | Same interpretation as ADF |
| **KPSS** | “The series *is* stationary” | Reject null → evidence *against* stationarity |

mtdata combines them into a short `conclusion`: `stationary`, `non_stationary`, `mixed`, or `inconclusive`.

**In mtdata:** `stationarity_test`. See [Does the price return to a mean?](TIME_SERIES_DIAGNOSTICS.md#does-the-price-return-to-a-mean)

### Log return
`log(price_t / price_{t-1})` — a standard transform for modeling and correlation. Closer to stationary than raw prices; additive over time.

### Autocorrelation / seasonality (periodogram)
**Autocorrelation** measures how much a value resembles an earlier one, such as that of 24 bars ago. A **periodogram** measures how strong waves of each length are. Together they show whether a series repeats, for example every 24 bars on H1, which is a day.

**In mtdata:** `seasonality_detect`. Volatility and volume repeat every day in most markets, returns do not. See [Does anything repeat?](TIME_SERIES_DIAGNOSTICS.md#does-anything-repeat)

### Outlier scores (MAD, IQR, z-score)
Ways to flag extreme bars:

| Method | Idea |
|--------|------|
| **z-score** | Distance from mean in standard deviations (sensitive to extremes) |
| **IQR** | Outside the interquartile range fence |
| **MAD** | Median absolute deviation — more robust to outliers |

**In mtdata:** `outliers_detect`. See [Which bars stand out?](TIME_SERIES_DIAGNOSTICS.md#which-bars-stand-out)

### Causal vs non-causal filters
A **causal** filter uses only past (and present) data — safe for live trading and honest backtests. A **non-causal** (zero-phase) filter uses future bars to smooth, which looks great on charts but **leaks** future information.

**In mtdata:** See [DENOISING.md](DENOISING.md); `denoise_list_methods` reports causality.

### LTTB (Largest Triangle Three Buckets)
A **downsampling** algorithm that keeps a small number of points while preserving visual shape (peaks/valleys). It does **not** smooth values — it drops rows.

**In mtdata:** `--simplify lttb` on data tools. See [SIMPLIFICATION.md](SIMPLIFICATION.md).

### Kalman filter
A recursive estimator that blends a simple process model with noisy observations — often used as an **adaptive smoother** for price or indicators.

**In mtdata:** `--denoise kalman` or `--denoise kalman_robust`. See [DENOISING.md](DENOISING.md).

### SuperSmoother
John Ehlers’ two-pole smoother: a causal low-pass tuned for bar data, with less lag than a simple moving average at a similar cutoff.

**In mtdata:** `--denoise supersmoother`. See [DENOISING.md](DENOISING.md).

### KAMA (Kaufman Adaptive Moving Average)
A moving average that speeds up when price is trending (high efficiency ratio) and slows down in chop.

**In mtdata:** `--denoise kama` (also an indicator). See [DENOISING.md](DENOISING.md) and [TECHNICAL_INDICATORS.md](TECHNICAL_INDICATORS.md).

### Pre-averaging
A high-frequency trick: smooth *increments* with a short kernel, then rebuild the price path. Helps when bounce and spread dominate the last few ticks.

**In mtdata:** `--denoise preaverage`. See [DENOISING.md](DENOISING.md).

### Wavelet (denoise / regimes)
Decomposes a series into frequency bands (detail vs trend). Used for **denoising** (drop noisy bands) and, in some regime modes, **energy-profile** style state labels.

**In mtdata:** denoise `wavelet`; regime method `wavelet` where enabled. See [DENOISING.md](DENOISING.md) and [forecast/REGIMES.md](forecast/REGIMES.md).

---

## Multi-asset relationships

### Correlation
How two series move **together** (usually on returns). High correlation ≠ “A causes B”; it is co-movement over the window.

**In mtdata:** `correlation_matrix`. See [CAUSAL_DISCOVERY.md](CAUSAL_DISCOVERY.md).

### Cross-correlation (lead / lag)
Correlation at different time lags: does A tend to move **before** B?

**In mtdata:** `cross_correlation`.

### Granger causality
A **predictive** test: does past of A improve forecasts of B beyond B’s own past? This is **not** philosophical causality — only lead-lag predictability in-sample.

**In mtdata:** `causal_discover_signals`. See [CAUSAL_DISCOVERY.md](CAUSAL_DISCOVERY.md).

### Cointegration
Two (or more) series can wander individually yet keep a **stable long-run relationship** (a mean-reverting spread). Classic pairs-trading intuition.

| Flavor | Idea |
|--------|------|
| **Engle–Granger** | Pairwise: regress one on the other, test residual stationarity |
| **Johansen** | Multivariate: how many cointegrating relations in a basket |

**In mtdata:** `cointegration_test` (`engle_granger` pairs or `johansen`). Prefer level/log-level transforms as documented in the tool.

---

## Technical Indicators

### Moving Average
The average price over the last N bars. Smooths out short-term fluctuations.

- **SMA:** Simple Moving Average (equal weights)
- **EMA:** Exponential Moving Average (recent bars weighted more)

### RSI (Relative Strength Index)
A momentum oscillator measuring speed and change of price movements. Range: 0-100.

**Interpretation:**
- RSI > 70: Potentially overbought (consider selling)
- RSI < 30: Potentially oversold (consider buying)
- RSI = 50: Neutral

### MACD (Moving Average Convergence Divergence)
Shows relationship between two moving averages.

**Components:**
- MACD line: Fast EMA - Slow EMA
- Signal line: EMA of MACD line
- Histogram: MACD - Signal

**Interpretation:** When MACD crosses above Signal, bullish momentum. Below, bearish momentum.

### ATR (Average True Range)
Measures volatility by averaging the true range (high-low including gaps) over N bars.

**Use case:** Setting stop-loss distance. A common rule is `SL = 2 × ATR`.

---

## Pattern Recognition

### Candlestick Patterns
Names for the shape of one or more candles in a row. Textbooks expect a certain move after each of
them. In our tests [no such move followed](forecast/PATTERN_SEARCH.md#candlestick-patterns).

**Examples:**
- **Engulfing:** The body covers the one before it, in the other colour (said to be a reversal)
- **Doji:** Open ≈ Close (indecision)
- **Hammer:** Small body with long lower wick (said to mark a bottom)

### Chart Patterns
Larger shapes that several swings of the price make together. Textbooks expect the price to run on
after it breaks out of them. In our tests [it did so in half of the cases](forecast/PATTERN_SEARCH.md#chart-patterns).

**Examples:**
- **Head and Shoulders:** Three highs, the middle one highest (said to end a rise)
- **Double Top/Bottom:** Two highs or lows at the same price (said to end a rise or a fall)
- **Triangle:** Two trend lines that approach each other (said to come before a larger move)

---

## Data & Execution

### OHLCV
Standard candle data format:
- **O**pen: First price of the period
- **H**igh: Highest price
- **L**ow: Lowest price
- **C**lose: Last price
- **V**olume: Trading activity

### Market Depth (DOM)
Order book showing pending buy/sell orders at various price levels.

### Slippage
Difference between expected execution price and actual fill price. Occurs due to market movement or insufficient liquidity.

**Example:** You place a market buy at 1.1750, but get filled at 1.1752. Slippage = 2 pips.

**Why it matters:** Slippage reduces profits and increases losses. Account for it when backtesting.

### Pip
Smallest price increment for a currency pair. For most pairs: 0.0001. For JPY pairs: 0.01.

**Example:** EURUSD moves from 1.1750 to 1.1775 = 25 pips.

**Note:** Some brokers show "pipettes" (5 decimal places), where 1 pip = 10 pipettes.

### Spread
Difference between bid (sell) and ask (buy) price. This is a transaction cost.

**Example:** Bid 1.1748, Ask 1.1750 → Spread = 2 pips.

**Impact:** You start every trade 1 spread behind. Tight spreads are crucial for scalping.

### Lot Size
Standard position size in forex:
- **Standard lot:** 100,000 units
- **Mini lot:** 10,000 units
- **Micro lot:** 1,000 units

**Example:** 0.1 lots of EURUSD = 10,000 EUR notional.

### Risk/Reward Ratio (RR)
Ratio of potential profit to potential loss.

**Formula:** RR = TP distance / SL distance

**Example:** TP = 50 pips, SL = 25 pips → RR = 2.0 (you risk 25 to make 50).

**Rule of thumb:** Higher RR means you can be wrong more often and still profit.

### Drawdown
Peak-to-trough decline in account equity.

**Example:** Account peaks at $10,000, drops to $8,500 → Drawdown = 15%.

**Maximum drawdown:** Largest historical drawdown. Key risk metric.

### VaR (Value at Risk)
The loss your positions are not expected to exceed over a holding period at a given confidence level.

**Example:** One-bar 95% VaR = $120 means that, 95% of the time, you should not lose more than $120 over the next bar.

**In mtdata:** Estimated for open positions by `trade_var_cvar_calculate`. By default it replays past moves at today's volatility (*filtered historical simulation*). See [TRADING_RISK.md](TRADING_RISK.md#choosing-a-method).

### CVaR (Conditional VaR / Expected Shortfall)
The average loss in the worst cases beyond the VaR threshold — a measure of **tail severity**. Also called **Expected Shortfall (ES)**.

**Example:** If the 95% VaR is $120, the 95% CVaR is the average loss across the worst 5% of outcomes, which is ≥ $120.

**In mtdata:** Returned alongside VaR by `trade_var_cvar_calculate`; portfolio tools may say ES. See [TRADING_RISK.md](TRADING_RISK.md) and [ADVANCED_ANALYTICS.md](ADVANCED_ANALYTICS.md).

### Sharpe ratio
Return per unit of volatility (often excess return / σ). Higher is “more reward per risk unit” under strong assumptions; sensitive to sample and path.

**In mtdata:** Appears in some backtest / strategy validation summaries. See [forecast/BACKTESTING.md](forecast/BACKTESTING.md) and [STRATEGY_TESTING.md](STRATEGY_TESTING.md).

### Dry-run
A **preview** of a trading request: validation and routing checks **without** sending the order to MT5. Clean dry-runs are necessary but not sufficient (broker margin/stops still apply live).

**In mtdata:** `trade_place`, `trade_modify`, and `trade_close` default to preview mode (`--dry-run true`). Set `--dry-run false` explicitly for live execution. See [TRADING_SAFETY.md](TRADING_SAFETY.md).

### Trade guardrails
Optional environment limits: allowed symbols, max volume, max risk % of equity, blocklists, etc. Defense-in-depth so a bad agent or typo cannot empty an account.

**In mtdata:** `MTDATA_TRADE_*` variables in [ENV_VARS.md](ENV_VARS.md#trade-guardrails); behavior in [TRADING_SAFETY.md](TRADING_SAFETY.md).

### MCP (Model Context Protocol)
A standard way for AI assistants (and other clients) to call tools on a server. mtdata exposes its research/trading tools over MCP transports (`mtdata-stdio`, `mtdata-streamable-http`, …).

**In mtdata:** [SETUP.md](SETUP.md#mcp-server) · [DEPLOYMENT.md](DEPLOYMENT.md).

### TOON
mtdata’s default **human-readable compact** text (one line per field, tables with a schema hint), in the CLI and from MCP tools. Use `--json` or `json=true` for scripts.

### NDJSON
**Newline-delimited JSON** — one JSON object per line. The `mtdata-cli shell` batch mode prints this so a script can read each command’s result separately.

### SAX / PAA
Ways to squash a long series into a short *symbolic* or averaged sketch (used by some `--simplify` modes). They are for compact comparison, not for pricing an order. See [SIMPLIFICATION.md](SIMPLIFICATION.md).

### Markout
How price moved *after* your fill, at a few delays (1s, 5s, …). Positive markout usually means the fill aged well; it is a research metric, not a broker fee.

### Implementation shortfall
The gap between the price when you *decided* and the price you *got*, with all costs: spread, [slippage](#slippage) and fees. In mtdata, these are the `costs` of `trade_execution_quality`, counted from the moment when the order reached the broker. See [ADVANCED_ANALYTICS.md](ADVANCED_ANALYTICS.md#execution-quality).

**In mtdata:** [CLI.md](CLI.md) · [OUTPUT.md](OUTPUT.md).

### Microstructure
Tick-level structure of the market: spreads, quote updates, short-horizon liquidity — “how the tape behaves,” not daily chart patterns.

**In mtdata:** `market_microstructure_analyze`. See [ADVANCED_ANALYTICS.md](ADVANCED_ANALYTICS.md).

### Execution quality
What it costs to get orders filled, and how close the prices come to those that you saw.

**In mtdata:** `trade_execution_quality`. See [ADVANCED_ANALYTICS.md](ADVANCED_ANALYTICS.md#execution-quality).

### Relative strength
How one symbol’s performance compares to peers or a basket over a window (not the RSI indicator).

**In mtdata:** `market_relative_strength`. See [ADVANCED_ANALYTICS.md](ADVANCED_ANALYTICS.md#relative-strength).

---

## External Tools and Techniques

### Finviz
A financial visualization platform providing fundamental data, stock screening, insider trading activity, analyst ratings, and market news for US equities. Data is delayed 15–20 minutes.

**In mtdata:** Finviz is an internal adapter for `news`, `calendar`, `equity_profile`, `screener`, and `asset_performance`. See [FINVIZ.md](FINVIZ.md).

### QuantLib
**Plain idea:** a calculator library for option-style prices. mtdata uses it locally; you do not need a live options feed for `options_barrier_price`.

An open-source C++ library (with Python bindings) for quantitative finance, providing pricing engines for exotic options, yield curves, and calibration routines.

**In mtdata:** Used for barrier option pricing (`options_barrier_price`) and Heston model calibration (`options_heston_calibrate`). See [OPTIONS_QUANTLIB.md](OPTIONS_QUANTLIB.md).

### Heston Model
**Plain idea:** volatility itself wanders (it is not a fixed number), which matters for option-style prices.

A stochastic volatility model where the asset price and its variance follow correlated stochastic processes. Characterized by five parameters: v0 (initial variance), kappa (mean reversion speed), theta (long-run variance), sigma (vol of vol), and rho (correlation).

**When to use:** Pricing barrier options and exotic derivatives where constant-volatility (Black-Scholes) assumptions are inadequate. `options_heston_calibrate` reads the five numbers from the options of one expiration. See [OPTIONS_QUANTLIB.md](OPTIONS_QUANTLIB.md#fit-the-smile).

### Optuna
**Plain idea:** a library that searches for good settings, and learns from earlier tries where better ones are likely.

Its sampler decides what to try next: TPE and CMA-ES learn from earlier results, and random does not.

**In mtdata:** Used by the [search for forecast settings](forecast/TUNING.md) and by `forecast_barrier_optimize` with `optimizer=optuna`.

### Barrier Option
A financial derivative whose payoff depends on whether the underlying asset's price reaches a specified barrier level. Types include knock-in (activated when barrier is hit) and knock-out (extinguished when barrier is hit).

**In mtdata:** Barrier analysis is central to TP/SL optimization. See [BARRIER_FUNCTIONS.md](BARRIER_FUNCTIONS.md).

### Support and Resistance
Prices at which the market turned before: support lies below the current price, resistance above it.
Many traders expect price to pause or reverse there again. In our test on 14 markets it did so no more often than at any
other price, so use them for orientation.

**In mtdata:** Listed by `support_resistance_levels`, nearest first, and by the Web API `/api/support-resistance` endpoint. See [LEVELS.md](LEVELS.md) and [WEB_API.md](WEB_API.md).

### Pivot Points
Formula-derived price levels (a central pivot plus resistances R1–R3 and supports S1–S3) computed from the prior bar's high, low, and close. Common methods include classic, Fibonacci, Camarilla, Woodie, and DeMark.

**In mtdata:** Computed by `pivot_compute_points`. See [LEVELS.md](LEVELS.md).

### Volume Profile (POC, VAH, VAL)
A distribution of traded volume across price rather than time. The **Point of Control (POC)** is the most-traded price; the **Value Area** (bounded by **VAH** and **VAL**) is the price range that contains a chosen share of volume (70% by default).

**In mtdata:** Computed by `volume_profile_levels` from ticks, or estimated from one-minute bars. See [LEVELS.md](LEVELS.md#volume_profile_levels).

### Confluence
A price zone in which levels of different kinds lie close together: pivots, support/resistance, Fibonacci, volume profile.
It sounds like strong evidence, but there are so many levels that nearly all such zones arise by chance. In our test on 14
markets price turned back there no more often than elsewhere.

**In mtdata:** Listed by `confluence_levels`, nearest first. See [LEVELS.md](LEVELS.md#confluence_levels).

### Fundamental Analysis
Evaluating a security by examining its intrinsic value through financial statements, earnings, revenue, P/E ratios, and other economic data — as opposed to technical analysis which focuses on price/volume patterns.

**In mtdata:** The Finviz commands provide fundamental data for US equities. See [FINVIZ.md](FINVIZ.md).

### Temporal Analysis
Comparing how a symbol behaves at different hours, on different weekdays or in different months. How far prices move and how much is traded repeats from day to day. In which direction they move hardly does.

**In mtdata:** `temporal_analyze` shows both, and says whether a rise at some time is more than chance. See [TEMPORAL.md](TEMPORAL.md).

---

## See also

| Topic | Doc |
|-------|-----|
| Forecasting stages & methods | [FORECAST.md](FORECAST.md) · [forecast/METHODS.md](forecast/METHODS.md) |
| Regimes & change points | [forecast/REGIMES.md](forecast/REGIMES.md) |
| Barriers, edge, Kelly objectives | [BARRIER_FUNCTIONS.md](BARRIER_FUNCTIONS.md) |
| VaR, sizing, stress | [TRADING_RISK.md](TRADING_RISK.md) |
| Live orders, dry-run | [TRADING_SAFETY.md](TRADING_SAFETY.md) |
| Stationarity, outliers, vol cone | [TIME_SERIES_DIAGNOSTICS.md](TIME_SERIES_DIAGNOSTICS.md) |
| Correlation, Granger, cointegration | [CAUSAL_DISCOVERY.md](CAUSAL_DISCOVERY.md) |
| Indicators & denoise | [TECHNICAL_INDICATORS.md](TECHNICAL_INDICATORS.md) · [DENOISING.md](DENOISING.md) |
| Levels (pivots, POC, confluence) | [LEVELS.md](LEVELS.md) |
| Full doc map | [docs/README.md](README.md) |
