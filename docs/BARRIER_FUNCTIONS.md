# Barrier functions

**Audience:** User

Answer a simple question: **“If I pick a profit target and a stop, how often would a simulated path hit the target first?”**

A **barrier** is just a price line that ends the story when touched — take-profit (bank a win) or stop-loss (cut a loss). mtdata walks many imaginary paths and counts the outcomes. Use this *after* you have a market picture and a sense of typical movement — not as a standalone “buy” signal.

Beginner walkthrough: [SAMPLE-TRADE.md](SAMPLE-TRADE.md) (one pair). Grid search lives in [SAMPLE-TRADE-ADVANCED.md](SAMPLE-TRADE-ADVANCED.md).

**Dense terms:** [Barrier](GLOSSARY.md#barrier) · [Monte Carlo](GLOSSARY.md#monte-carlo-simulation) · [GBM](GLOSSARY.md#gbm-geometric-brownian-motion) · [Edge](GLOSSARY.md#edge) · [Kelly](GLOSSARY.md#kelly-criterion) · [prob_tp_first](GLOSSARY.md#prob_tp_first) · [grid_style](GLOSSARY.md#grid_style)

**Related:** [Glossary](GLOSSARY.md) · [Sample trade](SAMPLE-TRADE.md) · [CLI](CLI.md) · [Uncertainty](forecast/UNCERTAINTY.md) · [Volatility](forecast/VOLATILITY.md)

---

## Quick start

### 1) Probability for one TP/SL pair

Percent barriers are expressed in percent (for example, `take_profit: 0.40` with `unit: pct` means **0.40%**, not 40%). The same KV dialect is accepted by `forecast_barrier_prob --barrier` and `labels_triple_barrier --barrier` (commas or spaces between pairs, or JSON). `ticks` is the broker trade tick/point (0.1 pip on typical 5-digit FX), not conventional FX pips; use `unit=pips` for forex pip distances.

```bash
mtdata-cli forecast_barrier_prob EURUSD --timeframe H1 --horizon 12 --direction long --barrier 'kind=tp_sl,unit=pct,take_profit=0.40,stop_loss=0.60' --json
mtdata-cli labels_triple_barrier EURUSD --timeframe H1 --barrier 'kind=tp_sl,unit=pct,take_profit=0.40,stop_loss=0.60' --json
```

JSON is equivalent:

```bash
mtdata-cli forecast_barrier_prob EURUSD --timeframe H1 --horizon 12 --direction long --barrier '{"kind":"tp_sl","unit":"pct","take_profit":0.40,"stop_loss":0.60}' --json
```

Look for `prob_tp_first`, `prob_sl_first`, `prob_no_hit`, and
`probability_edge` in the output. The optimizer uses `edge` for its scored
objective; the single-pair probability response does not alias that field.

**Defaults**: `--method mc_gbm_bb`, `--horizon 12`, `--direction long` and 10,000
simulated paths. The default simulator also counts touches *between* simulated bar
closes (a “Brownian bridge” correction). When the two levels are close enough that
one bar could reach both, it samples which was touched first. Wider pairs sample
each level on its own, and `bridge_joint_first_passage: false` marks their same-bar
order as an approximation.

Methods that evaluate only simulated closes report
`intra_bar_hit_detection: simulated_bar_close` and emit an undercount warning. Close-only methods such as `mc_gbm` cannot observe dual
intrabar hits, so a non-default `same_bar_policy` is rejected with guidance to
use `mc_gbm_bb`. The default `sl_first` is recorded as
`same_bar_policy_applied=false` / `same_bar_policy_reason=close_only_path`.
Compact output keeps Wilson intervals, `n_sims`, `history_bars_used`, and a
concise `history_window` so simulation precision is visible. These intervals
measure finite Monte Carlo noise under the fitted path model; they do not
measure uncertainty about real-world market edge.

### 2) Search for “good” TP/SL levels

```bash
mtdata-cli forecast_barrier_optimize EURUSD --timeframe H1 --horizon 12 --json
```

Start without extra settings. The defaults adapt to the symbol, timeframe and horizon:

| What | Default | Why |
|------|---------|-----|
| TP/SL range | About half to twice the move to expect over your horizon | One fixed percentage range is far too wide on M5 and too narrow on D1 |
| Volatility (typical move per bar) | Recent bars, adjusted for the time of day | Quiet and busy hours touch barriers at very different rates |
| Drift (average price change per bar) | A quarter of the historical average | The rest is mostly noise that makes random price moves look profitable |
| Simulator | `mc_gbm_bb` | Most accurate on past prices ([comparison](#speed-vs-accuracy-trade-off)) |
| Paths | 10,000 | With fewer, the best of many candidates looks better than it is |

To choose the range yourself, pass any of `tp_min`, `tp_max`, `sl_min` and `sl_max`
in `--params`. Results changed from an older version? See
[Restore the previous defaults](#restore-the-previous-defaults).

`non_viable` is a normal answer. It usually means that no pair is expected to earn more
than it costs ([why](#where-expected-value-comes-from)).

---

## What these numbers mean

You will see three probabilities on a take-profit / stop-loss query:

| Field | Plain idea |
|-------|------------|
| `prob_tp_first` | Share of paths that touched the **win** line first. |
| `prob_sl_first` | Share of paths that touched the **loss** line first. |
| `prob_no_hit` | Share of paths that hit **neither** before time ran out. |

With the default `same_bar_policy=sl_first` (or `tp_first`), `prob_tp_first + prob_sl_first + prob_no_hit` is about 1. Under `neutral`, same-bar ties sit in `prob_same_bar` / `prob_unresolved` instead of being assigned to TP or SL, so use `prob_tp_first + prob_sl_first + prob_same_bar + prob_no_hit`. A large `prob_no_hit` usually means the lines are far away or the horizon is short. These are simulation counts, not a broker guarantee.

**Deeper detail** (methods, grids, Kelly / EV objectives) starts below.

---

## Core Concepts

### What is a Barrier?

A barrier is a price level that, when touched, triggers an event:
- **Take-Profit (TP)**: Profit-taking level
- **Stop-Loss (SL)**: Risk-limiting level

### The Barrier Problem

Given:
- Current price: `S₀`
- TP level: `B_tp`
- SL level: `B_sl`
- Time horizon: `T` (number of bars)
- Trade direction: long/short

We want to compute:
- `P(TP first)`: Probability TP is hit before SL
- `P(SL first)`: Probability SL is hit before TP
- `P(no hit)`: Probability neither is hit by time T
- `E[time to hit]`: Expected time until resolution

### Which tool models what

Four tools compute barrier outcomes, and they deliberately make different
execution assumptions. Numbers are not interchangeable between them; pick the one
that matches your question.

| Tool | Question it answers | Price path | Barrier touch test |
|------|--------------------|------------|--------------------|
| `forecast_barrier_prob` | What are the odds for one TP/SL pair from here? | Simulated forward paths | Simulated bar closes, or a Brownian bridge for intra-bar hits |
| `forecast_barrier_optimize` | Which TP/SL pair looks best from here? | Simulated forward paths | Same as above, across a candidate grid |
| `labels_triple_barrier` | What would this rule have labeled historically? | Actual history | Raw intrabar high/low by default, or closes only |
| `strategy_validate` | What would trading this rule have returned historically? | Actual history | Raw intrabar high/low, non-overlapping trades |

The two forecast tools measure TP/SL distances from the executable **entry**
quote but score simulated paths against the executable **exit** quote (bid for
longs, ask for shorts), reported as `simulation_reference_price`. A barrier placed
inside the current spread is therefore already resolved before the first
simulated bar; both tools reject that geometry rather than reporting a
probability the path matrix cannot observe. Use `--as-of`, `--start`, or `--end`
for candle-close-anchored research with no spread embedded in the geometry.

The two historical tools anchor on the completed bar close and model no spread in
the barrier geometry, so their hit rates are systematically more optimistic than a
live-quoted forecast at the same distances. `strategy_validate` charges the
spread and the other costs to each trade's result instead. It also holds one
position at a time, which makes its trade count far lower than the label count
from `labels_triple_barrier` over the same history.

Both `labels_triple_barrier` and the forecast tools expose `same_bar_policy` for
bars that touch both barriers, but only when intrabar extremes are in play.
Close-only labeling cannot produce a both-touched bar, so the label output reports
`labeling_spec.same_bar_policy_applied: false` in that mode.

---

## Available Methods & Algorithms

### 1. Monte Carlo GBM (`mc_gbm`)

**Algorithm**: Geometric Brownian Motion simulation

**Mathematical Model**:
```
Δ log S = μ + σ Z
S_{t+1} = S_t * exp(Δ log S)
```
where:
- `μ` = average **log return** per bar. By default the average price grows at a quarter of its historical rate, so `μ` is that growth minus `½σ²`
- `σ` = volatility to expect per bar, by default from recent bars and the time of day
- `Z` = standard normal draw (antithetic pairs by default in `forecast_barrier_prob`)

**How it works**:
1. Calibrate μ and σ from historical log-returns ([options](#override-drift-and-volatility))
2. Generate N random paths using the formula above (with antithetic variance reduction by default for more stable estimates)
3. Count paths that hit TP first vs SL first

Antithetic paths come in mirrored pairs, so they are not `n_sims` independent
draws and a plain `p(1-p)/n` interval would be wrong in both directions: too
narrow for `prob_no_hit`, too wide for the first-hit probabilities. Each reported
Wilson interval is therefore sized by that outcome's own design effect, and the
resulting effective counts are echoed under
`probability_effective_sample_size` with `probability_ci_basis:
"wilson_design_effect_adjusted"`. `forecast_barrier_optimize` draws independent
paths and reports `wilson_independent_paths`.

**Strengths**:
- Fast and stable
- Minimal assumptions
- Works with limited history

**Weaknesses**:
- Assumes constant volatility over the horizon
- Sees only bar closes, so it misses touches inside a bar
- Ignores fat tails
- No regime awareness

**When to use**:
- Short horizons (< 20 bars)
- Stable market conditions
- Quick screening of many TP/SL combinations
- Baseline for comparison

**Real-life example**:
> **Scenario**: EURUSD scalp on 5-minute chart, horizon = 12 bars (1 hour)
>
> **Why GBM**: Short timeframe, relatively stable intraday volatility, need fast results for live trading
>
> **Command**:
> ```bash
> mtdata-cli forecast_barrier_prob EURUSD --timeframe M5 --horizon 12 --method mc_gbm --barrier '{"kind":"tp_sl","unit":"pct","take_profit":0.2,"stop_loss":0.15}'
> ```

---

### 2. Brownian Bridge GBM (`mc_gbm_bb`)

**Algorithm**: GBM with Brownian Bridge correction

**Mathematical Model**:
The Brownian Bridge is a Brownian motion conditioned to return to a specific
value at time T. It improves touch estimates by accounting for the path between
endpoints. For close TP/SL pairs, the first exit from the pair is sampled jointly.

**Key insight**: If we know the log-price at the ends of a bar, the probability of hitting a log-barrier `b = ln B` between those closes is:
```
P(hit | X_t, X_{t+1}) = exp(-2 * (b - X_t)(b - X_{t+1}) / σ²)
```
where `X = ln S` and `σ` is the per-bar log-return standard deviation (Δt = 1 bar).

**How it works**:
1. Generate GBM paths as normal
2. Apply bridge correction between each time step
3. Detect hits that occur "between" discrete simulation points

**Strengths**:
- Most accurate simulator on past prices, or level with the best, from M5 to D1
- Captures touches inside a bar, in the right order when TP and SL are close

**Weaknesses**:
- Slightly slower than plain GBM
- Assumes constant volatility over the horizon

**When to use**:
- By default, at any horizon
- Tight TP/SL (near current price)
- Scalping strategies
- When precision matters more than speed

**Real-life example**:
> **Scenario**: Crypto scalping on 1-minute BTC chart, TP = 0.1%, SL = 0.08%, horizon = 6 bars
>
> **Why Bridge**: Tiny barriers, very short horizon - need to capture hits that occur between 1-minute marks
>
> **Command**:
> ```bash
> mtdata-cli forecast_barrier_prob BTCUSD --timeframe M1 --horizon 6 --method mc_gbm_bb --barrier '{"kind":"tp_sl","unit":"pct","take_profit":0.1,"stop_loss":0.08}'
> ```

---

### 3. HMM Monte Carlo (`hmm_mc`)

**Algorithm**: Hidden Markov Model with regime-switching

**Mathematical Model**:
```
State s_t ∈ {1, 2, ..., K} (hidden)
Return r_t ~ N(μ_{s_t}, σ_{s_t})
Transition: P(s_t = j | s_{t-1} = i) = A_{ij}
```

**How it works**:
1. Fit a Gaussian HMM to log-returns (Baum-Welch)
2. Use its transition matrix and filtered final state distribution
3. Simulate state paths via Markov chain
4. Sample returns conditional on current state
5. Build price paths

If fitting cannot support the requested number of states, barrier probability
and optimization outputs expose `sim_meta.requested_n_states` and
`sim_meta.fitted_n_states`. Optimization also emits an HMM state-collapse
warning and reports `effective_method: single_regime_gaussian_mc` when every
simulation batch fits only one state.

**Strengths**:
- Captures volatility regimes (low/high vol)
- Adapts to changing market conditions
- More realistic than constant-volatility models
- Follows the trend of the current regime if you set `drift_mode=historical` ([why not by default](#override-drift-and-volatility))

**Weaknesses**:
- Requires more history (200+ bars)
- Computationally intensive
- Needs careful initialization

**When to use**:
- Medium to long horizons (10-100 bars)
- Clearly regime-switching markets
- Swing/position trading
- When volatility clustering is evident

**Real-life example**:
> **Scenario**: GBPUSD swing trade on 4H chart, horizon = 48 bars (8 days)
>
> **Why HMM**: Markets show clear regimes - trending days vs consolidation periods
>
> **Command**:
> ```bash
> mtdata-cli forecast_barrier_prob GBPUSD --timeframe H4 --horizon 48 --method hmm_mc --barrier '{"kind":"tp_sl","unit":"pct","take_profit":1.5,"stop_loss":1.0}' --params "n_states=2 n_sims=5000"
> ```

---

### 4. GARCH Monte Carlo (`garch`)

**Algorithm**: Generalized Autoregressive Conditional Heteroskedasticity

**Mathematical Model**:
```
r_t = μ + ε_t
ε_t = σ_t * z_t, z_t ~ N(0,1)
σ_t² = ω + α * ε_{t-1}² + β * σ_{t-1}²
```

**How it works**:
1. Fit GARCH(1,1) to scaled returns
2. Forecast volatility path conditional on history
3. Simulate returns using time-varying σ_t
4. Build price paths

**Strengths**:
- Explicit volatility modeling
- Captures volatility clustering
- Widely studied and validated
- Good for risk forecasting

**Weaknesses**:
- Requires `arch` package
- Needs substantial history (100+ bars)
- Assumes normal innovations
- Sensitive to parameter initialization

**When to use**:
- Volatility clustering is strong (high autocorrelation in squared returns)
- Risk management focus
- Options pricing or volatility trading
- When you need volatility forecasts, not just prices

**Real-life example**:
> **Scenario**: SPY options hedge on daily chart, horizon = 20 days
>
> **Why GARCH**: Volatility clustering is well-documented in equity indices; need accurate vol for options
>
> **Command**:
> ```bash
> mtdata-cli forecast_barrier_prob SPY --timeframe D1 --horizon 20 --method garch --barrier '{"kind":"tp_sl","unit":"pct","take_profit":3.0,"stop_loss":2.0}' --params "p=1 q=1"
> ```

---

### 5. Bootstrap (`bootstrap`)

**Algorithm**: Circular block bootstrap

**How it works**:
1. Compute historical returns
2. Sample contiguous blocks of returns. By default `block_size` is just long
   enough for the serial dependence in the returns (the Politis–White estimate)
3. Concatenate blocks to create synthetic paths
4. No parametric assumptions

**Strengths**:
- Non-parametric (no distribution assumptions)
- Preserves autocorrelation structure
- Captures fat tails and skew
- Works with any return distribution

**Weaknesses**:
- Limited to historical patterns
- Cannot extrapolate beyond observed volatility
- Requires long history for good coverage

**When to use**:
- Non-normal returns with complex patterns
- When you suspect model misspecification
- Validation of parametric models
- Markets with structural breaks

**Real-life example**:
> **Scenario**: Emerging market FX (e.g., USDTRY), horizon = 24 bars
>
> **Why Bootstrap**: Returns have fat tails, skew, and jumps that parametric models miss
>
> **Command**:
> ```bash
> mtdata-cli forecast_barrier_prob USDTRY --timeframe H1 --horizon 24 --method bootstrap --barrier '{"kind":"tp_sl","unit":"pct","take_profit":2.0,"stop_loss":1.5}' --params "block_size=5"
> ```

---

### 6. Heston Model (`heston`)

**Algorithm**: Stochastic volatility (Heston 1993)

**Mathematical Model**:
```
dS_t = μS_t dt + √v_t S_t dW_t^1
dv_t = κ(θ - v_t) dt + ξ√v_t dW_t^2
dW_t^1 dW_t^2 = ρ dt
```

**Parameters**:
- `κ`: mean reversion speed
- `θ`: long-term variance
- `ξ`: volatility of volatility
- `ρ`: correlation between price and vol
- `v₀`: initial variance

**Strengths**:
- Captures leverage effects (ρ)
- Stochastic volatility
- Closed-form option pricing available
- More realistic than GBM

**Weaknesses**:
- Complex parameter estimation
- Requires many assumptions
- Computationally expensive
- Hard to calibrate

**When to use**:
- Equity options trading
- When leverage effect is important
- Long-dated derivatives
- Academic/research contexts

**Real-life example**:
> **Scenario**: AAPL options strategy, horizon = 60 days
>
> **Why Heston**: Need stochastic vol + leverage effect for accurate option pricing
>
> **Command**:
> ```bash
> mtdata-cli forecast_barrier_prob AAPL --timeframe D1 --horizon 60 --method heston --barrier '{"kind":"tp_sl","unit":"pct","take_profit":10.0,"stop_loss":5.0}' --params "kappa=2.0 theta=0.04 xi=0.3 rho=-0.5"
>
> `kappa` / `theta` / `xi` / `v0` overrides use the **annual** QuantLib/literature
> convention (θ=0.04 ⇒ 20% annual vol) and are converted to the per-bar clock.
> Omit them to calibrate from history: the long-run variance matches the history,
> and a GARCH(1,1) fit sets how fast variance changes and reverts. The payload `sim_meta.param_time_unit`
> reports which family was used.
> ```

---

### 7. Jump Diffusion (`jump_diffusion`)

**Algorithm**: Merton jump-diffusion

**Mathematical Model**:
```
dS_t = (μ - λk)S_t dt + σS_t dW_t + S_t dJ_t
J_t: compound Poisson process with log-normal jumps
```

**Parameters**:
- `jump_lambda`: jump intensity (frequency)
- `jump_mu`: mean jump size
- `jump_sigma`: jump size volatility
- `jump_threshold`: outlier threshold for calibration

**Strengths**:
- Captures sudden price jumps
- Models tail events
- Better for crisis periods
- Accounts for news events

**Weaknesses**:
- Difficult to calibrate reliably
- Many parameters
- Overfits easily
- Requires long history

**When to use**:
- Earnings announcements
- Major news events
- Cryptocurrency markets
- Crisis periods

**Real-life example**:
> **Scenario**: Trading around FOMC announcement, horizon = 4 hours
>
> **Why Jump Diffusion**: Expecting discrete price jumps from news, not continuous movement
>
> **Command**:
> ```bash
> mtdata-cli forecast_barrier_prob EURUSD --timeframe M15 --horizon 16 --method jump_diffusion --barrier '{"kind":"tp_sl","unit":"pct","take_profit":0.5,"stop_loss":0.3}' --params "jump_lambda=0.5 jump_mu=0.001 jump_sigma=0.002"
> ```

---

### 8. Automatic Selection (`auto`)

`auto` uses `mc_gbm_bb`, or `closed_form` for a single price level. Older versions
picked a model from tail size and volatility clustering. Scored on past prices, that
rule did worse than `mc_gbm_bb` at every timeframe.

To compare models on your own symbol first, add
`--params "selection_mode=walk_forward"`. It replays `mc_gbm_bb`, `bootstrap` and
`mc_gbm` on recent outcomes and uses the one with the lowest error
([details](#compare-models-before-selecting-one)).

`auto` accepts the settings these models share, such as `drift_mode`. Volatility
settings need `--method mc_gbm` or `mc_gbm_bb`.

```bash
mtdata-cli forecast_barrier_prob EURUSD --timeframe H1 --horizon 12 --method auto --params "selection_mode=walk_forward" --barrier '{"kind":"tp_sl","unit":"pct","take_profit":0.5,"stop_loss":0.3}'
```

---

## Calibration and validation

### Override drift and volatility

**Drift** is the average price change per bar. Every simulator keeps a quarter of
the historical average (`drift_mode=shrunk` with `drift_shrinkage=0.75`). The rest is
mostly estimation noise: with the full average, about two in three random walks
without any trend looked worth trading. Two other modes also set the average price:

- `zero` expects no change, so no pair has an expected profit before costs
- `adaptive` keeps more of the historical average the clearer it is (squared signal
  divided by squared signal plus estimated variance)

With these three, the paths of every simulator are rescaled so that their average
follows the chosen drift exactly. The remaining modes set the average **log** return:

- `historical` uses the full historical mean. `hmm_mc` and the other simulators then
  also act on the trend they learn themselves, such as that of the current regime
- `ewma` gives recent returns more weight
- `manual` takes your value from `mu`

The difference matters for volatile symbols. A log return that averages zero still
lifts the average price by half the variance per bar. With 3% daily moves, that alone
adds about 0.5% to a 12-day long trade.

**Volatility** settings apply to `mc_gbm` and `mc_gbm_bb`; the other simulators
model volatility themselves. The default, `volatility_mode=adaptive`, averages recent
bars (one from 100 bars ago counts about a third as much as the latest), allows for
each hour’s usual activity, and scales to the hours ahead. Other values are
`historical` (standard deviation of the whole history), `ewma`, `robust` (scaled
median absolute deviation), `garch` (one-step GARCH volatility held constant over
the horizon, requires `arch`), or `manual` with `sigma`.

`mu` is annual **log** drift and `sigma` is annual volatility, both decimal
fractions. For example `--mu 0 --sigma 0.5` models zero log drift and 50% annual
volatility for `mc_gbm`, `mc_gbm_bb` and `closed_form`. The optimizer accepts them in
`params`. The bridge uses the same per-bar volatility as the paths. `calibration.per_bar`
in the output shows the values used: `price_drift` is the growth of the average price
and `mu` the average log return.

#### Restore the previous defaults

```bash
mtdata-cli forecast_barrier_optimize EURUSD --timeframe H1 --horizon 12 --grid-style fixed --params "drift_mode=historical,volatility_mode=historical,bridge_mode=independent,n_sims=4000"
```

### Read the quality summary

Both probability and optimizer results include `quality` and `assessment`,
even in compact detail. Check `quality.max_probability_ci95_width` for
simulation noise and `quality.window_stability` for sensitivity to history.
`not_tested` means no evidence was collected. `assessment.flags` highlights
issues such as a direction reversal, stress loss, incomplete cost assumptions
or over 50% timeouts. `wide_sampling_interval` means a width above 0.10.
`unavailable` means no fill or no selected pair. `no_flags` describes the
checks that ran; it does not imply predictive accuracy or trade readiness.
Review `execution_blockers` separately.

### Check a GBM simulation

`analytic_reference` gives continuous first-exit probabilities for the same
constant drift, volatility, exit quote and levels (the selected pair on a
grid). `max_absolute_difference` is the largest discrepancy across TP, SL and
timeout. A close-only simulation can differ even with millions of paths.
Agreement checks the calculation, not whether GBM describes the market.

With `mc_gbm_bb`, `params.bridge_mode` controls how touches inside a bar are
ordered. `joint` samples the first exit conditional on each pair of log-price
endpoints. The image expansion accounts for a crossing of the opposite level
before a close outside the interval. Ties have zero probability; the full hit
curves count first exits. `adaptive`, the default, uses joint sampling for widths up
to six one-bar log standard deviations and independent draws for wider barriers,
where the two differ by less than half a percentage point. `independent` never
samples jointly and overstates same-bar ties for close levels. The optimizer reports the selected pair's bridge model.

### Validate probabilities on history

```bash
mtdata-cli forecast_barrier_backtest EURUSD --barrier 'unit=pct,take_profit=0.4,stop_loss=0.6' --horizon 12 --lookback 250 --steps 60 --cost-bps 2 --detail full
```

Each forecast uses only the trailing `lookback` completed bars. The next
`horizon` OHLC bars determine the outcome. `spacing` defaults to the horizon
and must avoid overlapping outcomes. Opening gaps through stops fill at the
open; otherwise both levels touched in the same bar follow `same_bar_policy`
(default stop first, `neutral` adds a fourth outcome with zero gross return).
Timeouts use the last close. Net EV deducts `cost_bps` once per trade.

Lower multiclass Brier score, log loss and expected calibration error (`ece`)
are better. Positive Brier skill beats a baseline of past outcomes with one
pseudo-count per class. Compare predicted and observed frequencies in each
reliability bin. Wilson intervals and Brier standard errors are approximate:
neighboring forecasts can share training history. Fewer than 50 samples or
20 per bin warrant caution. Volatility regimes compare trailing 20-bar
volatility (at most half the training window) with training volatility at
each anchor, using 0.75 and 1.25 as cutoffs.

### Compare models before selecting one

`method=auto` uses `mc_gbm_bb` unless you ask for a comparison. On unfiltered,
immediate-entry data, `params.selection_mode=walk_forward` compares GBM with and
without bridges and bootstrap on the latest 50–60 disjoint OHLC outcomes, with 250
training bars per fit. It uses the requested percentage distances (converted
from the exit quote) or the center of the optimizer grid. `model_selection`
records the experiment and any fallback. Lower Brier loss wins after penalties
for calibration error, changes between halves and log loss. The current
volatility regime gets 25% weight if at least 15 observations match. Missing
evidence or nonpositive winning skill keeps `mc_gbm_bb`. These scores are
used for selection; reserve later data to evaluate the selected model.

For optimizer `method=ensemble`, set `params.ensemble_agg=performance` for
the same comparison across explicit `ensemble_methods` (defaults here:
`mc_gbm_bb`, `bootstrap`, `mc_gbm`). Weights decay exponentially with excess
penalized loss (scale 0.1) and shrink 20% toward equal weights. The ensemble
falls back to its median if evidence is incomplete. Use `weighted_mean` for
manually supplied weights.

### Test an assumed entry

Pass `entry={"type":"hypothetical","price":45950,"spread":5}` to either
TP/SL tool. The spread is in price units; a short exits on the ask, starting
at 45955. The analysis assumes a fill, uses historical returns and stays
research-only. Do not also supply an optimizer spread cost.

For a pending scenario on either tool use, for example,
`{"type":"sell_limit","price":45950,"expiry_bars":12,"invalidation_price":44750,"spread":5}`
with `direction=short`. Buy/sell limits and stops are supported. The latest
completed bid close anchors the simulation. Entry and cancellation use simulated
entry-side closes, including the expiry bar. A fill assumes the specified price
and rebases subsequent returns there, without modeling gap slippage. `horizon`
counts full bars **after** the fill. `prob_fill`, `prob_cancelled`, `prob_expired`
partition submitted paths; TP/SL rates use only fills. `unconditional` includes
the chance of filling. A touch is not a rejection/retest signal. For robustness
checks on an exit grid, supply a hypothetical fill instead.

```bash
mtdata-cli forecast_barrier_prob BTCUSD --direction short --entry '{"type":"sell_limit","price":45950,"expiry_bars":12,"spread":5}' --barrier 'unit=pct,take_profit=1,stop_loss=1.5' --horizon 8
```

### Check sensitivity to the history window

Set `params.calibration_windows` to `[100,250,500]` in a simulation or
optimizer request to compare the same levels, anchor and seed across trailing
windows of completed bars. The optimizer checks its selected pair. The largest
range of either first-hit probability is graded at `stability_thresholds`
(default `[0.05,0.10,0.20]`); a reversal is at least unstable. These are
diagnostic thresholds, not sampling confidence intervals.

## Optimization: Finding Optimal TP/SL

### Grid Search (`forecast_barrier_optimize`)

`boundary_analysis` flags a winner at a search limit. Set `params.boundary_expansion`
to a fraction up to 0.5 to probe beyond the selected edges once on a rectangular
grid. The diagnostic shows how far a better viable point moves; it cannot replace
the selection outside your bounds. An untested edge does not establish stability.

For explicit GBM or bootstrap grids, `robust_ev` ranks the mean return across
the original paths, twice the modeled costs, no expected price change, 25% higher
volatility, and independently seeded shorter histories (`calibration_windows`
or the latest half), less `robust_penalty` (default 1) times their standard
deviation. `worst_case_ev` uses the minimum. `stability_adjusted_ev` additionally
penalizes peaks relative to the four nearest tested pairs. `ev_lower_bound`
uses baseline net EV minus 1.96 simulation standard errors, not a guarantee
of future returns. Viable results require a positive selected score.

Use `--search-profile robust` with a GBM simulator to combine `robust_ev`
(in place of default `ev`), two seeds, drift checks, calibration windows,
walk-forward checks and a 15% boundary probe. The default minimum resolution
is 70%. Set `min_prob_resolve` and `max_prob_no_hit` together to adjust it.

Searches combinations of TP/SL to maximize an objective function.

With `method=ensemble`, every member simulator evaluates the same TP/SL grid.
The default members, `mc_gbm_bb` and `heston`, assume constant and changing
volatility. Together they were as accurate on past prices as `mc_gbm_bb` alone;
adding more simulators made forecasts worse. Set `ensemble_methods` to choose others.
Because the grid is shared, ensembles do not use `refine` or `optimizer=optuna`.
The optimizer aggregates each candidate's metrics by `ensemble_agg` and optional
`ensemble_weights`, then selects the best aggregate candidate. Member metrics
for that exact TP/SL pair are returned under `best.member_metrics`; the ensemble
does not combine statistics from different member-specific optima.

**Search Profiles**: Control the compute budget with `--search-profile`:

| Profile | n_sims | n_trials | TP × SL levels | Refine |
|---------|--------|----------|-------------|--------|
| `fast` | 5,000 | 24 | 4 × 6 | off |
| `medium` (default) | 10,000 | 63 | 7 × 9 | off |
| `long` | 20,000 | 600 | 18 × 20 | on |
| `robust` | 5,000 per seed | grid only | 6 × 8 | off |

The levels are those of the default grid. With your own bounds (a fixed grid) they are
4 × 4, 7 × 9, 41 × 51 and 6 × 6.

Use `--search-profile fast` for the fast profile. Explicit `params` values such
as `n_sims` and `tp_steps` override the profile values. Parameter names are
strict and method-aware: unknown keys fail before history is fetched. The
documented `sims` alias remains accepted. Grid inclusion follows `--detail`
(`full`/`standard` include the candidate grid; `compact` omits it). Do not
pass `return_grid` inside `params`.

**Grid Styles**: the default, `grid_style=auto`, uses the fixed grid when you pass
any of `tp_min`, `tp_max`, `sl_min` or `sl_max`, and the volatility grid otherwise.
Distances that round to the same tick are tested once, so a low-priced symbol can
return fewer pairs than the grid suggests.

#### 1. Fixed Grid (`grid_style=fixed`)
```
TP: [tp_min, tp_max] with tp_steps points
SL: [sl_min, sl_max] with sl_steps points
Total combinations: tp_steps × sl_steps
```

**Use case**: General purpose, known reasonable ranges

**Example**:
```bash
mtdata-cli forecast_barrier_optimize EURUSD --timeframe H1 --horizon 12 --mode pct --params "tp_min=0.25 tp_max=1.5 tp_steps=7 sl_min=0.25 sl_max=2.5 sl_steps=9"
```

---

#### 2. Volatility Grid (`grid_style=volatility`)
Scales TP/SL to the move to expect over your horizon

**Algorithm**:
```
expected_move = volatility per bar * sqrt(horizon)

TP: from vol_min_mult (0.5) to vol_max_mult (2.0) times expected_move
SL: from 0.8 * vol_min_mult (0.4) times expected_move
    to vol_sl_multiplier (4) times that narrowest stop
```

No level is closer than the largest of twice the trading costs, two ticks,
`vol_floor_pct` and `vol_floor_ticks`. The search covers the same prices whether
`mode` is `pct`, `pips` or `ticks`.

**Use case**: The default. The same settings suit M5 scalps and D1 swings

Volatility is the same recent, time-of-day-aware estimate the default simulator uses.
Set `vol_window` to use the plain standard deviation of that many bars instead.
`tp_steps` and `sl_steps` set the number of levels.

**Example**:
```bash
mtdata-cli forecast_barrier_optimize EURUSD --timeframe H1 --horizon 12 --grid-style volatility --params "vol_min_mult=0.8 vol_max_mult=3.0"
```

---

#### 3. Ratio Grid (`grid_style=ratio`)
Fixes risk/reward ratio

**Algorithm**:
```
For each SL in [sl_min, sl_max]:
  For each ratio in [ratio_min, ratio_max]:
    TP = SL * ratio
```

**Use case**: When you want specific risk/reward profiles

**Example**:
```bash
mtdata-cli forecast_barrier_optimize EURUSD --timeframe H1 --horizon 12 --mode pct --grid-style ratio --params "ratio_min=1.5 ratio_max=3.0 ratio_steps=5 sl_min=0.3 sl_max=1.0 sl_steps=5"
```

---

#### 4. Preset Grid (`grid_style=preset`)
Pre-configured ranges for trading styles

**Presets**:
- `scalp`: TP 0.08-0.60%, SL 0.20-1.20%
- `intraday`: TP 0.25-1.50%, SL 0.25-2.50%
- `swing`: TP 0.60-3.50%, SL 0.50-4.50%
- `position`: TP 1.00-8.00%, SL 0.75-6.00%

**Use case**: Quick setup for standard trading styles

Note:
- `--preset` implies `--grid-style preset` when `--grid-style` is omitted. Explicit `--grid-style fixed|volatility|ratio` still rejects `--preset`.
- Presets are stored in percentage terms.
- In `mode=ticks`, the optimizer converts those preset percentages to tick-size distances using the current reference price.
- That means named presets in tick mode are not portable across different price levels.

**Example**:
```bash
mtdata-cli forecast_barrier_optimize EURUSD --timeframe H1 --horizon 12 --mode pct --grid-style preset --preset swing
```

---

### Objectives

Choose what to optimize. Each objective answers a different trading question:

#### Quick Reference Table

| Objective | Formula | Best For |
|-----------|---------|----------|
| `edge` | `P(win) - P(loss)` | General purpose, consistent win rate |
| `prob_tp_first` | `P(win)` | Maximize win rate only |
| `prob_resolve` | `1 - P(no hit)` | Ensure trades complete |
| `kelly` | `P(tp_first) - P(sl_first)/net_RR` | Unconditional Kelly edge proxy |
| `kelly_cond` | Kelly on resolved trades only | Position sizing (ignoring timeouts) |
| `ev` | `P(tp_first)*net_TP - P(sl_first)*net_SL + P(no_hit)*timeout_MTM` | Maximize full-path profit per trade |
| `ev_cond` | EV on resolved trades only | Profit per trade (ignoring timeouts) |
| `ev_per_bar` | `EV / mean_time_in_trade_all_paths` | Fast trades, capital turnover |
| `profit_factor` | Sum of winning realized payoffs / sum of losing realized payoffs, over resolved paths only | Risk/reward ratio focus |
| `min_loss_prob` | Minimize `P(loss)` | Capital preservation |
| `utility` | `mean(log1p(path_payoff * unit_to_return))`; `unit_to_return` is `0.01` for pct, `pip_size / entry` for pips, and `tick_size / entry` for ticks | Risk-averse trading |

#### Detailed Descriptions

**`edge`** — *"How often do I win vs lose?"*
- Measures raw probability advantage
- Edge = 0.20 means you win 20% more often than you lose
- **Use when:** You want consistent winners, regardless of payoff size
- **Limitation:** Ignores how much you win/lose

**`ev` (Expected Value)** — *"What's my average profit per trade?"*
- Accounts for both probability AND payoff size
- Includes the horizon mark-to-market payoff for paths that hit neither barrier
- Same-bar ties contribute zero gross payoff when `same_bar_policy=neutral`; configured round-trip costs still apply
- When spread, slippage, or commission inputs are supplied, EV is net of those costs
- EV = 0.15% means you expect to gain 0.15% per trade on average
- **Use when:** Payoff asymmetry matters (e.g., small wins, big losses)
- **Limitation:** Favorable timeout drift can dominate the barrier-hit edge; inspect
  `ev_unresolved`, `prob_no_hit`, and `phantom_profit_risk`

**`ev_per_bar`** — *"What's my profit per unit of time?"*
- Normalizes EV by how long trades take
- Uses unconditional time-in-trade, so unresolved paths count at full horizon
- Favors fast trades over slow ones with same total EV
- **Use when:** Capital turnover matters (reinvesting profits)
- **Limitation:** May favor trades with higher transaction costs

**`kelly`** — *"How strong is the barrier edge for sizing?"*
- An unconditional two-barrier Kelly edge proxy; timeout probability shrinks the value
- Uses net reward/risk when trading costs are supplied
- Do not use the raw value directly as a lot or capital fraction
- `kelly_cond` is the standard two-outcome Kelly fraction after conditioning on
  TP/SL resolution; use fractional Kelly and an independent risk cap for sizing
- **Use when:** Comparing barrier candidates with the same timeout semantics
- **Limitation:** Neither variant models horizon mark-to-market outcomes; default
  `ev` does, so Kelly and EV use different timeout payoff assumptions

**`prob_resolve`** — *"Will my trade actually close?"*
- Probability that TP or SL is hit within the horizon
- High value means trades complete; low value means many expire
- **Use when:** You need trades to close (e.g., day trading)
- **Limitation:** High resolve doesn't mean profitable

**`profit_factor`** — *"What's my gains-to-losses ratio?"*
- Profit factor > 1 means profitable; > 2 is very good
- Summed from each simulated path's realized payoff rather than from
  `P(win) * net_TP / P(loss) * net_SL`, so it reflects gap-aware stop fills and
  the `same_bar_policy` you chose instead of assuming every stop fills exactly at
  the barrier
- Uses net wins/net losses when trading costs are supplied
- Paths that hit neither barrier are excluded from both the numerator and the
  denominator
- Returns `null` with a `profit_factor_note` when a candidate produced no
  simulated losses, since the ratio is undefined
- Because it ignores timeouts, this objective (like `min_loss_prob`) applies a
  default `min_prob_resolve` floor of 0.20 so that a candidate resolving 2% of
  the time cannot win on a lossless handful of paths. Pass
  `--params "min_prob_resolve=0"` to opt out; the value in effect is reported at
  `constraints_applied.min_prob_resolve` alongside
  `constraints_applied.min_prob_resolve_source`.
- **Use when:** Comparing strategies by risk/reward
- **Limitation:** Doesn't account for trade frequency

**`min_loss_prob`** — *"How do I avoid losses?"*
- Minimizes probability of stop-loss being hit
- **Use when:** Capital preservation is priority
- **Limitation:** May result in tiny TP or trades that never resolve

**`utility`** — *"What's my risk-adjusted outcome?"*
- Logarithmic utility penalizes large losses more than it rewards equivalent gains
- Naturally avoids bets that could wipe you out
- **Use when:** Risk-averse trading, avoiding ruin
- **Limitation:** More theoretical than practical

Notes:
- `_cond` variants (e.g., `ev_cond`, `kelly_cond`) calculate metrics only on trades that resolved (hit TP or SL), ignoring timeouts, and remain cost-adjusted when trading costs are supplied.
- `ev_per_bar` uses unconditional time-in-trade (`t_hit_resolve_mean_all`), counting unresolved paths at horizon expiry.
- `t_hit_tp_median` and `t_hit_sl_median` are conditional medians for paths that hit that barrier; `t_hit_tp_median_cond` and `t_hit_sl_median_cond` are aliases.
- `edge_vs_breakeven` compares the win rate conditional on TP/SL resolution with the matching two-outcome break-even rate. Full-path EV is kept separate because it includes timeout mark-to-market.

#### Where expected value comes from

With the default drift settings, the average profit of every pair is close to:

```
drift × average time in trade − costs
```

TP and SL set how often you win and how much, but not whether the trade pays on
average. So:

- If nothing is viable, more levels rarely help. The past trend is too weak to cover
  the costs, or it points the other way.
- If pairs are viable, `ev` favors wide levels that keep the trade open longer. Treat
  the result as a bet that the trend continues. Use `min_prob_resolve` or
  `max_median_time` to exclude pairs you would not trade.

#### How exits are priced

`exit_fill_basis` in standard and full output says how simulated exits are valued:

- `barrier_level` (`mc_gbm_bb`): the path is known to touch the level, so both TP
  and SL fill there.
- `crossing_close` (every other simulator): only bar closes are visible, so an exit
  noticed at a close is valued at that close, for wins and losses alike. Pretending
  that stops still filled at their level would show a profit on a fair coin flip.
- `stops_at_adverse_crossing`: a cautious choice you make with `gap_aware_stops=true`
  in `params`. Stops fill at the first simulated price beyond the level, while targets
  fill at the level, like a resting limit order. The result adds
  `realized_loss_mean` and `gap_aware_stops`.

Payoffs use levels rounded to the symbol's tick size, shown as `tp_effective` and
`sl_effective`.

---

### Two-Stage Refinement

**Problem**: Coarse grid may miss optimal values

**Solution**:
1. Run coarse grid search
2. Zoom around best result
3. Run fine grid in zoomed region

**Parameters**:
- `refine=true`: Enable refinement
- `refine_radius=0.3`: Search within ±30% of best
- `refine_steps=5`: Points per dimension in refinement

**Example**:
```bash
mtdata-cli forecast_barrier_optimize EURUSD --timeframe H1 --horizon 12 --mode pct --params "tp_min=0.25 tp_max=1.5 tp_steps=5 sl_min=0.25 sl_max=2.5 sl_steps=5 refine=true refine_radius=0.35 refine_steps=7"
```

---

### Constraints

Filter candidates before ranking:

| Constraint | Description | Example |
|------------|-------------|---------|
| `min_prob_win` | Minimum tie-adjusted TP-first probability | `0.5` (50%) |
| `max_prob_no_hit` | Maximum no-hit probability | `0.2` (20%) |
| `min_prob_resolve` | Minimum probability that TP or SL is hit | `0.3` (30%) |
| `min_barrier_pct` / `min_barrier_pips` / `min_barrier_ticks` | Minimum TP and SL distance, in the unit matching `mode` | `2.0` |
| `min_barrier_multiplier` | Minimum TP and SL distance as a multiple of round-trip cost | `2.0` (default) |
| `max_median_time` | Maximum median bars to resolution, counting resolved paths only | `10` |

The minimum barrier distance is `max(min_barrier_<unit>, min_barrier_multiplier ×
round-trip cost)`, where round-trip cost is the modeled total of spread,
slippage, and commission. Pass the `min_barrier_*` key that matches your `mode`:
`min_barrier_pips` with `mode=pct` is rejected rather than ignored, because a
floor in the wrong unit cannot be compared to the barrier grid. The resolved
values are echoed under `constraints_applied`.

`max_median_time` is evaluated against the median over resolved paths only, so a
candidate that resolves rarely but quickly can satisfy it. Pair it with
`min_prob_resolve` or `max_prob_no_hit` when you need trades to actually close.

**Example**:
```bash
mtdata-cli forecast_barrier_optimize EURUSD --timeframe H1 --horizon 12 --mode pct --params "tp_min=0.5 tp_max=2.0 tp_steps=5 sl_min=0.5 sl_max=2.0 sl_steps=5 min_prob_win=0.55 max_prob_no_hit=0.15 max_median_time=8"
```

---

### Statistical Robustness

`forecast_barrier_optimize` can attach extra diagnostics for Monte Carlo quality. This is useful when you want to check whether the selected TP/SL pair is stable enough to trust for research or discretionary trading review.

Enable the full set with `statistical_robustness=true` in `params` or with the Python keyword arguments.
To run one check alone, name it, for example `enable_oos_validation=true`.

**What it currently adds:**
- Minimum simulation guidance based on the requested CI width
- Convergence diagnostics for the metric you optimize
- Cross-seed stability checks for the selected barrier pair
- Optional bootstrap uncertainty for `prob_win`, `prob_loss`, `ev`, `edge`, `kelly`, and related metrics
- Optional power analysis
- Optional local sensitivity analysis around the selected `tp` and `sl`
- Drift-stress scenarios (enabled with statistical robustness by default)
- Independent-seed post-selection evaluation and full-search selection stability
- Optional held-out walk-forward validation with `enable_oos_validation=true`

Every optimizer run also reports the selected candidate's EV standard error and
a Bonferroni-adjusted simulation-precision interval over the searched candidate
set. This is a convergence diagnostic only: changing `n_sims` can tighten the
interval, but cannot create evidence of market edge, so it does not control the
trade gate. Economic viability, costs, unresolved-path behavior, and explicit
validation diagnostics remain separate decisions.

**Important:** These checks do not make a trade valid by themselves. They are quality controls on the simulation and on the optimizer output.

#### Selection bias and the trade gate

The metrics on `best` are the maximum over every candidate the search evaluated,
so they are optimistically biased: some of the winning value is Monte Carlo luck
that happened to favor that TP/SL pair. Two diagnostics measure that bias, and
both can now close the trade gate:

- `post_selection_evaluation` re-scores the selected pair on seeds the search
  never saw and averages them. Its `optimism` field is the in-sample value minus
  the independent estimate. If the independent EV is negative, `trade_gate_passed`
  becomes `false` with the flag `post_selection_ev_negative`, because the reported
  positive EV came from selection rather than edge.
- `walk_forward_oos` (enable with `enable_oos_validation=true`) re-runs the
  search on truncated history and measures what the chosen pair actually did next.
  Negative `mean_realized_ev` sets the flag `walk_forward_ev_negative` and also
  closes the gate.

`cross_seed_stability` reports two distinct things, which are easy to conflate:

- `metrics` holds the seed-to-seed spread of the **selected pair, held fixed**, so
  it measures estimator noise. `metric_basis` records this.
- `selection_stability` records how often each seed's own search picked the same
  pair. `selected_pair_frequency` counts reruns that selected a candidate;
  `selected_pair_frequency_all_seeds` also includes successful simulations
  where no candidate passed the filters. A low `selected_pair_frequency` means the grid has many
  near-indistinguishable candidates, not that the metrics are noisy.

For signed metrics such as `ev`, `edge`, and `kelly`, a coefficient of variation
is meaningless when values straddle zero. Those metrics report `cv: null` and are
listed under `sign_unstable_metrics` with a reason: the sign is not reproducible.
That is a statement about missing edge, not about needing a larger `n_sims`.

#### Python Example

```python
from mtdata.forecast.barriers_optimization import forecast_barrier_optimize

result = forecast_barrier_optimize(
    symbol="EURUSD",
    timeframe="H1",
    horizon=12,
    objective="ev",
    statistical_robustness=True,
    target_ci_width=0.05,
    n_seeds_stability=3,
    enable_bootstrap=True,
    n_bootstrap=500,
    enable_power_analysis=True,
    enable_sensitivity_analysis=True,
    sensitivity_params=["tp", "sl"],
    params={"seed": 42},
)
```

#### CLI Example

```bash
mtdata-cli forecast_barrier_optimize EURUSD --timeframe H1 --horizon 12 --objective ev --params "statistical_robustness=true,target_ci_width=0.05,n_seeds_stability=3,enable_bootstrap=true,n_bootstrap=500,enable_power_analysis=true,seed=42" --json
```

Use Python when you want to pass `sensitivity_params` explicitly.

#### Parameters

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `statistical_robustness` | `False` | Enables the extra diagnostics block |
| `target_ci_width` | `0.05` | Requested width used for minimum-simulation guidance |
| `n_seeds_stability` | `3` | Number of seed re-runs requested for the selected barrier pair |
| `enable_convergence_check` | `True` with robustness | Adds a non-overlapping batch-means precision diagnostic |
| `convergence_threshold` | `0.01` | Precision to reach: percent of price per trade for EV and `utility`, a plain number for probabilities and ratios |
| `enable_bootstrap` | `False` | Adds `bootstrap_uncertainty` |
| `n_bootstrap` | `200` | Number of bootstrap resamples |
| `enable_power_analysis` | `False` | Adds `power_analysis` |
| `power_effect_size` | `0.05` | Effect size assumed in the power calculation |
| `enable_sensitivity_analysis` | `False` | Adds local `tp`/`sl` sensitivity checks |
| `sensitivity_params` | `["tp", "sl"]` | Parameters varied in the sensitivity pass |
| `enable_drift_stress` | `True` with robustness | Stress the selected pair over multiples of the average price change in use |
| `drift_stress_multipliers` | `[0, 0.5, 1, 1.5]` | Drift scenarios to evaluate |
| `enable_oos_validation` | `False` | Enable held-out walk-forward selection and realized validation |
| `oos_folds` | `5` | Number of walk-forward folds |
| `oos_n_sims` | `1000` | Maximum simulation paths per fold |
| `oos_holdout_bars` | `250` | Trailing history reserved for folds |

#### Output Shape

When enabled, the result can include:

```json
{
  "min_sims_recommended": 1537,
  "statistical_robustness": {
    "minimum_simulations": {
      "recommended": 1537,
      "used": 10000,
      "target_ci_width": 0.05,
      "confidence": 0.95
    },
    "convergence_diagnostic": {
      "converged": true,
      "objective": "ev",
      "current_estimate": 0.0216,
      "ci_half_width": 0.0075,
      "threshold": 0.01
    },
    "cross_seed_stability": {
      "stable": true,
      "n_seeds": 3,
      "seeds_attempted": 3,
      "seeds_succeeded": 3,
      "metrics": {
        "prob_win": {
          "mean": 0.55,
          "std": 0.02,
          "cv": 0.036
        }
      }
    },
    "bootstrap_uncertainty": {
      "prob_win": {
        "mean": 0.55,
        "std": 0.018,
        "ci_low": 0.51,
        "ci_high": 0.59
      }
    },
    "power_analysis": {
      "power": 0.92,
      "min_n_for_80_power": 3200
    },
    "sensitivity_analysis": {
      "tp": {
        "success": true,
        "values_tested": 5
      }
    }
  }
}
```

Only the sections you enable are returned. `cross_seed_stability` may also report an error if fewer than two seed re-runs succeed.

#### Practical Use

- For a quick research pass, start with `target_ci_width=0.10`, `n_seeds_stability=2`, and leave bootstrap off.
- For a fuller review, use `target_ci_width=0.05`, `n_seeds_stability=3`, and turn on bootstrap.
- Treat a wide batch-means CI, unstable cross-seed candidate selection, or poor held-out EV as a reason to increase `n_sims`, simplify the setup, or reject it.
- Sensitivity analysis is most useful after you already have a candidate worth inspecting; it is not a replacement for the main grid search.

Walk-forward validation supports every grid style. Each fold calibrates only on
bars available before that fold, rebuilds a volatility grid from those bars, and
selects a pair. The pair is then scored on the raw bars that followed: highs and
lows when the history has them (`path_basis: historical_ohlc`), closes otherwise.
`realized_ev_se` shows how uncertain the average is; five folds rarely settle
anything. This remains a research check, not an execution backtest: it does not
replay bid/ask quotes or know the order of touches inside a bar.

---

## Real-Life Trading Scenarios

### Scenario 1: Scalping EURUSD

**Context**: 5-minute chart, quick trades, tight spreads

**Requirements**:
- Fast execution
- High win rate
- Short holding time

**Method Selection**:
```bash
# The default simulator counts touches inside a bar
mtdata-cli forecast_barrier_optimize EURUSD --timeframe M5 --horizon 6 --method mc_gbm_bb --mode pct --grid-style preset --preset scalp --objective kelly_cond --params "refine=true refine_radius=0.25"
```

**Interpretation**:
- Look for `kelly_cond > 0` (positive edge after costs)
- `prob_resolve > 0.7` (most trades close out)
- `t_hit_resolve_median < 4` (fast resolution)

---

### Scenario 2: Swing Trading Gold

**Context**: 4H chart, multi-day holds, volatility spikes

**Requirements**:
- Handle regime changes
- Account for volatility clustering
- Wider stops

**Method Selection**:
```bash
# The ensemble adds a model with changing volatility; the search range adapts by itself
mtdata-cli forecast_barrier_optimize XAUUSD --timeframe H4 --horizon 60 --method ensemble --params "vol_max_mult=3.0 min_prob_win=0.5" --objective edge
```

**Interpretation**:
- Look for `edge > 0.1` (10% advantage)
- Check `prob_no_hit` (avoid if too high)
- Verify `time_to_tp_seconds.median` aligns with swing timeframe

---

### Scenario 3: Post-Earnings Options

**Context**: AAPL daily chart, jump risk from earnings

**Requirements**:
- Model jumps
- Short horizon (1-5 days)
- High volatility expected

**Method Selection**:
```bash
# Jump diffusion captures earnings moves
mtdata-cli forecast_barrier_optimize AAPL --timeframe D1 --horizon 5 --method jump_diffusion --mode pct --params "jump_lambda=0.3 tp_min=3.0 tp_max=10.0 tp_steps=5 sl_min=2.0 sl_max=6.0 sl_steps=5" --objective ev
```

**Interpretation**:
- Focus on `ev` (expected value)
- Check `prob_same_bar` (should be low)
- Verify jump parameters via `model_summary`

---

### Scenario 4: Range-Bound Market

**Context**: EURUSD in tight range, mean reversion

**Requirements**:
- High probability of no hit
- Small barriers
- Quick resolution if hit

**Method Selection**:
```bash
# Bootstrap preserves range characteristics
mtdata-cli forecast_barrier_optimize EURUSD --timeframe H1 --horizon 12 --method bootstrap --mode pct --params "tp_min=0.2 tp_max=0.6 tp_steps=5 sl_min=0.2 sl_max=0.6 sl_steps=5 max_prob_no_hit=0.3" --objective prob_resolve
```

**Interpretation**:
- High `prob_resolve` (trades close out)
- Low `prob_no_hit`
- Balanced `prob_win` and `prob_loss`

---

### Scenario 5: Multi-Asset Screening

**Context**: Finding best setups across 20 pairs

**Requirements**:
- Automated selection
- Consistent comparison
- Fast processing

**Method Selection**:
```bash
# The defaults adapt to each pair
for pair in EURUSD GBPUSD USDJPY AUDUSD NZDUSD USDCAD USDCHF; do
  mtdata-cli forecast_barrier_optimize $pair --timeframe H1 --horizon 12 --objective edge --top-k 1
done
```

**Interpretation**:
- Rank pairs by `edge` from `best` output
- Check `search_config` to see the range searched for each pair
- Filter by `prob_resolve > 0.6`

---

## Output Interpretation

### TP/SL Probability Query

```json
{
  "success": true,
  "method": "mc_gbm_bb",
  "prob_tp_first": 0.62,
  "prob_sl_first": 0.28,
  "prob_no_hit": 0.10,
  "probability_edge": 0.34,
  "time_to_tp_bars": {"mean": 6.2, "median": 5.0},
  "time_to_sl_bars": {"mean": 4.8, "median": 4.0}
}
```

**Interpretation**:
- `prob_tp_first = 0.62`: 62% chance TP hits first
- `prob_sl_first = 0.28`: 28% chance SL hits first
- `prob_no_hit = 0.10`: 10% chance neither hits
- `probability_edge = 0.34`: 34 percentage-point probability bias (TP prob - SL prob)
- **Decision**: A positive value favors TP-first outcomes, but is not expected
  value and does not account for payoff asymmetry or trading costs

---

### Optimization Output

```json
{
  "best": {
    "tp": 0.85,
    "sl": 0.62,
    "rr": 1.37,
    "prob_win": 0.58,
    "prob_loss": 0.32,
    "prob_no_hit": 0.10,
    "prob_resolve": 0.90,
    "edge": 0.26,
    "kelly": 0.34,
    "kelly_cond": 0.47,
    "ev": 0.22,
    "ev_cond": 0.32,
    "ev_per_bar": 0.03,
    "profit_factor": 2.45,
    "utility": 0.18,
    "t_hit_resolve_mean": 6.8,
    "t_hit_resolve_median": 6.0
  }
}
```

**Interpretation**:
- **TP/SL**: 0.85% / 0.62% (RR = 1.37)
- **Win prob**: 58% (conditional on resolution: 58/(58+32) = 64%)
- **Edge**: 26% raw (TP prob − SL prob)
- **Resolve prob**: 90% of paths hit TP/SL within the horizon
- **Kelly**: 34% (raw), 47% conditional on resolution
- **EV**: 0.22% per trade; **EV per bar**: 0.03% based on unconditional time in trade
- **Profit factor**: 2.45 (wins/losses ratio)
- **Utility**: 0.18 (risk‑averse log utility)
- **Resolve time**: mean 6.8 bars, median 6 bars

**Decision**: This is a good setup - positive edge, reasonable RR, fast resolution.

---

## Common Pitfalls & Solutions

### Pitfall 1: Insufficient History

**Problem**: Method fails or gives unreliable results

**Solution**:
```bash
# Check history length first
mtdata-cli data_fetch_candles EURUSD --timeframe H1 --limit 500

# If insufficient, keep the default simulator, which needs the least history
mtdata-cli forecast_barrier_prob EURUSD --timeframe H1 --horizon 10 --barrier '{"kind":"tp_sl","unit":"pct","take_profit":0.2,"stop_loss":0.15}'
```

---

### Pitfall 2: Overfitting to Recent Volatility

**Problem**: Optimizer picks TP/SL that won't generalize

**Solution**:
```bash
# Check whether the odds change with the amount of history
--params "calibration_windows=[250,500,1000]"

# Re-run the search on past data and see what happened next
--params "enable_oos_validation=true"
```

---

### Pitfall 3: Ignoring No-Hit Probability

**Problem**: High edge but many trades never close

**Solution**:
```bash
# Add constraint
--params "max_prob_no_hit=0.2"

# Or optimize for resolve probability
--objective prob_resolve
```

---

### Pitfall 4: Wrong Method for Market Regime

**Problem**: One simulator may not suit your symbol

**Solution**:
```bash
# Compare models on this symbol's recent outcomes
--method auto --params "selection_mode=walk_forward"

# Or look at the regimes directly
mtdata-cli regime_detect EURUSD --timeframe H1 --method hmm --params "n_states=3"
```

---

### Pitfall 5: Not Accounting for Slippage/Spread

**Problem**: Paper trading results don't match reality

**Solution**:
- On a live request, the optimizer automatically applies a valid current bid/ask spread when no spread parameter is supplied.
- Supply commission and slippage assumptions explicitly, including `0` when that is intentional. Historical requests also require an explicit spread assumption.
- Top-level `--commission-bps-per-side` and `--slippage-bps` values are per fill side and are normalized to a two-sided round trip before optimization. Low-level `params` cost fields are already normalized totals.
- The `trading_costs.complete` and `missing_assumptions` fields describe the effective model. An incomplete model can support research output, but cannot pass the trade gate.
- `spread_pct`, `spread_bps`, and `spread_pips` are equivalent representations
  of the effective normalized spread; non-FX instruments report pips as null.
  The same rule applies to commission and slippage fields. Original user values
  remain under `trading_costs.explicit_inputs`, while live bid/ask fallback is
  identified by `spread_source=live_bid_ask`.
- When live entry and exit quote sides differ, the spread is already embedded
  by re-anchoring simulated paths to the executable exit quote. It remains in
  `cost_per_trade` for reporting but is excluded from `payoff_deduction`, with
  `spread_embedded_in_path_geometry=true`, so it is not charged twice.
- `tp_ticks` / `sl_ticks` are `trade_tick_size` distances only (broker tick/point, not FX pips). Use `unit=pips` for conventional forex pips. They do **not** subtract spread.

```bash
# Tick distances (no automatic spread adjustment)
mtdata-cli forecast_barrier_prob EURUSD --timeframe M5 --horizon 12 --barrier '{"kind":"tp_sl","unit":"ticks","take_profit":20,"stop_loss":15}'
# Complete explicit cost model (pip/bps inputs on forecast_barrier_optimize)
mtdata-cli forecast_barrier_optimize EURUSD --timeframe M5 --horizon 12 --params "spread_pips=1.2,slippage_pips=0.3,commission_bps=0"
```

---

## Advanced Tips

### 1. Multi-Horizon Analysis

Run multiple horizons to understand time dynamics:

```bash
for H in 6 12 24 48; do
  echo "Horizon $H bars:"
  mtdata-cli forecast_barrier_prob EURUSD --timeframe H1 --horizon $H --barrier '{"kind":"tp_sl","unit":"pct","take_profit":0.5,"stop_loss":0.3}' --json | jq '{horizon: .horizon, probability_edge: .probability_edge, prob_resolve: (.prob_tp_first + .prob_sl_first)}'
done
```

---

### 2. Regime-Conditional Analysis

Detect regimes first, then optimize per regime:

```bash
# Detect current regime
mtdata-cli regime_detect EURUSD --timeframe H1 --method hmm --params "n_states=2"

# If high-vol regime, use wider barriers
# If low-vol regime, use tighter barriers
```

---

### 3. Denoising for Cleaner Signals

```bash
# Apply denoising before simulation
mtdata-cli forecast_barrier_optimize EURUSD --timeframe H1 --horizon 12 --mode pct --grid-style preset --preset swing --denoise lowpass_fft --denoise-params "cutoff_ratio=0.1,causality=zero_phase"
```

---

### 4. Parameter Sensitivity

Test stability of results:

```bash
# Vary n_sims
for N in 1000 2000 5000 10000; do
  mtdata-cli forecast_barrier_prob EURUSD --timeframe H1 --horizon 12 --barrier '{"kind":"tp_sl","unit":"pct","take_profit":0.5,"stop_loss":0.3}' --params "n_sims=$N" --json | jq '.prob_tp_first'
done
```

---

### 5. Cross-Validation

Compare methods on same data:

```bash
for METHOD in mc_gbm_bb heston hmm_mc; do
  echo "Method: $METHOD"
  mtdata-cli forecast_barrier_prob EURUSD --timeframe H1 --horizon 12 --method $METHOD --barrier '{"kind":"tp_sl","unit":"pct","take_profit":0.5,"stop_loss":0.3}' --json | jq '{method: .method, probability_edge: .probability_edge, prob_resolve: (.prob_tp_first + .prob_sl_first)}'
done
```

---

## Performance Considerations

### Speed vs Accuracy Trade-off

| Method | Extra forecast error | Time per search |
|--------|----------------------|-----------------|
| `mc_gbm_bb` (default) | – | 0.2 s |
| `ensemble` (default members) | 0% | 0.4 s |
| `mc_gbm` | +3% | 0.1 s |
| `garch` | +4% | 0.1 s |
| `heston` | +4% | 0.1 s |
| `hmm_mc` | +5% | 0.2 s |
| `jump_diffusion` | +7% | 0.1 s |
| `bootstrap` | +7% | 0.1 s |

The error compares each method’s TP-first, SL-first and no-hit odds with what the
market did next (average Brier score, a squared error for probabilities; lower is
better). The test used 15 forex, index, crypto and stock symbols from one broker,
about 4,300 dates and seven combinations of timeframe (M5 to D1) and horizon. Every
single simulator other than the default was worse in all seven. Your symbol can differ;
[check it](#validate-probabilities-on-history). Times are for the `medium` profile
on a desktop computer.

### Optimization Speed

- **Grid size**: Touches are detected once per TP and SL level; each pair then adds a small scoring cost
- **Refinement**: Adds up to 25 pairs (`refine_steps` squared) around the best one
- **n_sims**: Linear scaling (2× sims = 2× time)

**Tips for speed**:
1. Keep the default profile for a few symbols; it takes well under a second
2. Use `--search-profile fast` to screen many symbols
3. Lower `n_sims` only as a last resort: with few paths, luck decides which pair wins
4. Use `--detail compact` to shorten the output

---

## Summary Decision Tree

```
Start with the defaults: no --method, no --grid-style, only your --horizon

If you want to know how much the answer depends on the model:
  → Use --method ensemble when optimizing
  → Compare with --method heston for a single pair

If you expect jumps you can describe (earnings, a data release):
  → Use jump_diffusion with your own jump_lambda, jump_mu and jump_sigma

If you want evidence for this symbol:
  → Run forecast_barrier_backtest
  → Or let recent history choose: --method auto --params "selection_mode=walk_forward"

If optimizing:
  → Use refine=true for finer steps around the best pair
  → Set constraints (min_prob_win, max_prob_no_hit)

Validate:
  → Check prob_no_hit < 0.2
  → Check probability_edge > 0 for probability responses, or best.edge > 0 for optimizer responses
  → Check median time fits your style
  → Run cross-validation across methods
```

---

## Quick Reference

### Most Common Commands

**Quick check**:
```bash
mtdata-cli forecast_barrier_prob EURUSD --timeframe H1 --horizon 12 --barrier '{"kind":"tp_sl","unit":"pct","take_profit":0.5,"stop_loss":0.3}'
```

**Find optimal**:
```bash
mtdata-cli forecast_barrier_optimize EURUSD --timeframe H1 --horizon 12 --params "refine=true"
```

**Closed-form check**:
```bash
mtdata-cli forecast_barrier_prob EURUSD --timeframe H1 --horizon 12 --method closed_form --direction long --barrier '{"kind":"single_price","level":1.1000}'
```

For a current request, barrier distance starts at the executable entry side
(ask for a long, bid for a short). Simulated exit-price paths start at the
opposite executable side (bid for a long, ask for a short), so the current
spread is present before a TP or SL can be reached. The response discloses both
anchors. The closed-form single-barrier calculation remains entry-side anchored.
`last_price_close` retains the model-data anchor. Requests with
`--as-of`, `--start`, or `--end` remain candle-close-anchored historical
research and are labeled `analysis_mode=historical_research`.

---

## Further Reading

- [FORECAST.md](FORECAST.md) - General forecasting documentation
- [SAMPLE-TRADE.md](SAMPLE-TRADE.md) - Example trading workflows
- [TROUBLESHOOTING.md](TROUBLESHOOTING.md) - Troubleshooting

---

*Last updated: 2026-12-23*
