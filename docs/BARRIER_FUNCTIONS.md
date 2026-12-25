# Barrier functions

**Audience:** User

Answer a simple question: **“If I pick a profit target and a stop, which one is the price likely to reach first, and does the trade pay on average?”**

A **barrier** is just a price line that ends a trade when touched: take-profit (bank a win) or stop-loss (cut a loss). mtdata works out how often each line is reached and what the trade earns after costs. Use it once you have a view of the market. It shows what a plan costs and what has to happen for it to pay. It does not know where the price will go.

Beginner walkthrough: [SAMPLE-TRADE.md](SAMPLE-TRADE.md) (one pair). Searching for levels continues in [SAMPLE-TRADE-ADVANCED.md](SAMPLE-TRADE-ADVANCED.md).

**Dense terms:** [Barrier](GLOSSARY.md#barrier) · [Spread](GLOSSARY.md#spread) · [Drift](GLOSSARY.md#drift-μ) · [EV](GLOSSARY.md#ev-expected-value) · [Kelly](GLOSSARY.md#kelly-criterion) · [prob_tp_first](GLOSSARY.md#prob_tp_first)

**Related:** [Glossary](GLOSSARY.md) · [Sample trade](SAMPLE-TRADE.md) · [CLI](CLI.md) · [Uncertainty](forecast/UNCERTAINTY.md) · [Volatility](forecast/VOLATILITY.md)

---

## Quick start

### 1) One take-profit and stop-loss pair

```bash
mtdata-cli forecast_barrier_prob EURUSD --timeframe H1 --horizon 12 --direction long --barrier 'kind=tp_sl,unit=pct,take_profit=0.3,stop_loss=0.2' --json
```

`--horizon 12` stands for the next 12 trading hours, counted from now on. With `unit=pct`, `0.3` means 0.3%, not 30%. Other units are `pips` for forex, `ticks` (the broker's smallest price step, 0.1 pip on most forex pairs) and `price` for absolute levels. `labels_triple_barrier --barrier` takes the same text, and both accept JSON.

A real answer for 12 hourly bars, slightly shortened:

```json
{
  "recommendation": "avoid",
  "verdict": "Loses 0.02% per trade on average: 0.0081% because the trend runs against it and 0.011% for costs.",
  "ev_pct": -0.01956,
  "ev_without_trend_pct": -0.01149,
  "ev_basis": "after all costs; commission and slippage are assumed",
  "prob_tp_first": 0.227,
  "prob_sl_first": 0.4834,
  "prob_no_hit": 0.2896,
  "tp_price": 1.07122,
  "sl_price": 1.06588,
  "reference_price": 1.06802,
  "trend": {
    "used_pct_per_bar": -0.001083,
    "needed_pct_per_bar": 0.001542,
    "past_pct_per_bar": -0.004334,
    "past_t_value": -2.701
  }
}
```

| Field | Plain idea |
|-------|------------|
| `recommendation`, `verdict` | What the numbers mean for you, and why ([rules](#what-decides-whether-a-trade-pays)) |
| `ev_pct` | Average result of one trade in percent of the price, including trades closed when time runs out |
| `ev_without_trend_pct` | The same if the price has no trend. It is always a loss of the costs, whatever levels you choose |
| `ev_basis` | Which costs are included. `assumed` ones are what is usual for you ([costs](#costs-and-the-two-sides-of-the-quote)) |
| `prob_tp_first`, `prob_sl_first` | Chance that the price reaches the target, or the stop, first |
| `prob_no_hit` | Chance that it reaches **neither** within `horizon` bars. The levels are then far away, or the time is short |
| `trend.used_pct_per_bar` | Average price change per bar behind these numbers, a quarter of the past one |
| `trend.needed_pct_per_bar` | The trend that would just pay the costs |
| `trend.past_pct_per_bar`, `trend.past_t_value` | What the price did over the last 2,000 bars, and how clearly. Chance explains a value between −2 and 2 |

### 2) Search for levels

```bash
mtdata-cli forecast_barrier_optimize EURUSD --timeframe H1 --horizon 12 --direction long --commission-bps-per-side 0.3 --slippage-bps 0.2 --json
```

Start without further settings. The defaults adapt to the symbol, the timeframe and the horizon:

| What | Default | Why |
|------|---------|-----|
| TP/SL range | About half to twice the usual move over your horizon | A fixed percentage range is far too wide on M5 and too narrow on D1 |
| Volatility (typical move per bar) | Recent bars, adjusted for the hours ahead | Quiet and busy hours reach levels at very different rates |
| Trend | A quarter of the past average | The rest is mostly noise that makes random price moves look profitable |
| Model | `mc_gbm_bb`, calculated exactly | No simulation luck, and the most accurate on past prices ([comparison](#how-accurate-the-models-are)) |
| Costs | The present spread, the commission of your own past deals, 0.2 basis points of slippage per fill | The same as in backtests and trade ideas |

A real answer, and a normal one:

```json
{
  "status": "non_viable",
  "status_reason": "Loses 0.02% per trade on average: 0.0025% because the trend runs against it and 0.017% for costs.",
  "recommendation": "avoid",
  "best": {
    "viable": false,
    "tp": 0.133,
    "sl": 0.1067,
    "tp_price": 1.06944,
    "sl_price": 1.06688,
    "prob_tp_first": 0.4021,
    "prob_sl_first": 0.5952,
    "prob_no_hit": 0.0027,
    "ev": -0.02003,
    "ev_without_trend": -0.01749
  },
  "distance_unit": "pct",
  "trend": {
    "used_pct_per_bar": -0.001083,
    "needed_pct_per_bar": 0.007325,
    "past_pct_per_bar": -0.004334,
    "past_t_value": -2.701
  },
  "trading_costs": {
    "cost_per_trade": 0.01749,
    "spread_source": "live_quote"
  },
  "candidates_evaluated": 63,
  "candidates_viable": 0
}
```

`non_viable` means that none of the 63 pairs earns more than it costs. `best` is then only the least bad pair, and `status_reason` says what speaks against it. In this case the price fell a little in the past, so a long trade pays for the trend and for the costs. Distances and results are in the unit of `--mode` (`pct`, `pips` or `ticks`), which `distance_unit` repeats.

---

## What decides whether a trade pays

For every pair of levels, the average result is close to:

```
trend × average time in the trade − costs
```

TP and SL set how often you win and how much, but they add nothing to the average. A near target wins often and loses big, a far one the other way round. Without a trend, both lose exactly the costs. So:

- If nothing is viable, more levels rarely help. The past trend is too weak to pay the costs, or it points the other way.
- If a pair is viable, it is a bet that the trend goes on. `ev` then favors wide levels, which keep the trade open longer.

| `recommendation` | When you see it |
|------------------|-----------------|
| `avoid` | The pair loses on average, chance explains the trend (`past_t_value` between −2 and 2), fewer than 5% of the trades reach the target, or there is no live quote |
| `review` | A clear past trend would pay for the trade. Look for reasons of your own |
| `trade` | You expect a trend yourself and passed it as `mu`, you named commission and slippage as well, and at least half of the trades reach a level in time |

Why a clear past trend is not enough: on past prices of 13 symbols, the 12 bars after one moved between 0.08 usual moves against it (H4) and 0.11 with it (D1) on average. Chance explains both. One in twenty price series without any trend also shows a clear one, on H1, H4 and D1 alike.

**If you expect a move yourself**, turn it into `mu`, an annual log return:

```
mu = expected move ÷ horizon × bars per year
```

A rise of 0.2% within 12 hourly bars of EURUSD is `0.002 ÷ 12 × 6240 = 1.04`. (Forex has 6,240 hourly bars a year. `forecast_barrier_prob` reports `bars_per_year` for a [single price level](#reach-one-price-level).)

```bash
mtdata-cli forecast_barrier_prob EURUSD --timeframe H1 --horizon 12 --mu 1.04 --barrier 'unit=pct,take_profit=0.3,stop_loss=0.2' --commission-bps-per-side 0.3 --slippage-bps 0.2
mtdata-cli forecast_barrier_optimize EURUSD --timeframe H1 --horizon 12 --params "mu=1.04" --commission-bps-per-side 0.3 --slippage-bps 0.2
```

Without the two costs, the answer is `review` at most, because then they are only assumed.

---

**Deeper detail** starts here: models, costs, checks on past prices and all settings of the search.

## Which tool does what

| Tool | Question it answers | Price path | When a level counts as reached |
|------|--------------------|------------|--------------------------------|
| `forecast_barrier_prob` | What are the odds for one pair from here? | A model of the coming bars | At any moment (default), or at bar closes for simulated methods |
| `forecast_barrier_optimize` | Which pair is best from here? | Same as above | Same as above |
| `forecast_barrier_backtest` | Were the odds right at past closes? | Model against the bars that followed | High and low of each bar |
| `labels_triple_barrier` | [What came first after each past bar?](forecast/UNCERTAINTY.md#what-came-after-each-past-bar) | Past bars | High and low by default, or closes only |
| `strategy_validate` | What would trading this rule have returned? | Past bars | High and low, one trade at a time |

### Costs and the two sides of the quote

A long trade is bought at the ask and closed at the bid, a short trade the other way round. Levels are measured from the entry side (`reference_price`), and the price path starts at the side at which the trade is closed (`simulation_reference_price`). The spread between them is therefore part of the odds: a target has to be crossed by the other side of the quote. A level inside the spread would end the trade at once and is refused.

- The spread comes from the current quote, or from `--spread-bps` if you pass it. Both give the same odds. `spread_source` is `live_quote`, `last_quote` (an old one, for example on a weekend), `given`, `entry` or `missing`.
- `--commission-bps-per-side` and `--slippage-bps` count per fill and are charged twice. They are deducted from every result. Leave them out, and the tools take the average commission of your own past deals in the symbol and a slippage of 0.2 basis points, as backtests and trade ideas do.
- Stops are filled at their level. `gap_aware_stops=true` in `--params` of the search fills them at the first bar close beyond it instead, which is more careful if your stops often slip. What that loses without a trend is part of `ev_without_trend`.
- `trading_costs.assumed` lists the costs that you did not name, and `trading_costs.missing_assumptions` those that nobody knows: the spread at a past moment, or the commission in a symbol that you have never traded. Pass `0` for costs that you do not pay. For one pair, `ev_basis` says the same in words, and `--detail standard` shows `trading_costs`, always in percent, such as `commission_pct`.
- The search also takes costs in `--params`, such as `spread_pips`, `slippage_bps` or `commission_pct`. These are totals of a round trip, not per fill.
- With `--as-of` or `--end`, prices start at a past close without a spread. Such answers never recommend a trade. `--start` alone means "learn from the bars since then"; prices start at the present quote.

## Models

`mc_gbm_bb` is calculated, not simulated, so `n_sims` and `seed` have no effect on it. The other methods simulate `n_sims` paths (10,000 by default, 1,000,000 at most) and state the standard error of their results as `ev_pct_se` or `ev_se`. A gain within two of these errors counts as none. They look only at bar closes, so they miss touches inside a bar.

| `--method` | What it assumes | Its own settings in `--params` |
|------------|-----------------|--------------------------------|
| `mc_gbm_bb` (default) | Constant volatility, touches count at any moment | `sigma`, `volatility_mode`, `ewma_lambda` |
| `mc_gbm` | The same, but seen at bar closes only | as above |
| `heston` | Volatility that changes at random and returns to its average | `kappa`, `theta`, `xi`, `rho`, `v0` (annual units; `theta=0.04` is 20% volatility) |
| `garch` | Volatility that follows recent moves; needs the `arch` package | `p`, `q` |
| `hmm_mc` | Switches between calm and busy regimes | `n_states` |
| `jump_diffusion` | Constant volatility with sudden jumps | `jump_lambda`, `jump_mu`, `jump_sigma`, `jump_threshold` |
| `bootstrap` | Blocks of past returns in a new order | `block_size` |
| `ensemble` (search only) | Average of several models | `ensemble_methods`, `ensemble_agg`, `ensemble_weights` |
| `auto` | `mc_gbm_bb`, or the best on recent bars with `selection_mode=walk_forward` | settings that its models share |

```bash
mtdata-cli forecast_barrier_prob GBPUSD --timeframe H4 --horizon 48 --method hmm_mc --barrier 'unit=pct,take_profit=1.5,stop_loss=1.0' --params "n_states=2"
mtdata-cli forecast_barrier_prob USDTRY --timeframe H1 --horizon 24 --method bootstrap --barrier 'unit=pct,take_profit=2.0,stop_loss=1.5' --params "block_size=5"
```

Unknown names in `--params` are refused before anything is loaded, with the names that the method accepts.

### Trend and volatility

`drift_mode` sets the trend, the average price change per bar:

| Value | Meaning |
|-------|---------|
| `shrunk` (default) | A quarter of the past average (`drift_shrinkage=0.75`). The rest is mostly noise |
| `zero` | No trend. Every pair then loses its costs |
| `adaptive` | More of the past average the clearer it is |
| `historical` | The full past average log return |
| `manual` | Your value of `mu` |

A volatile symbol whose log return averages zero still gains on average, because its gains are larger than its losses in percent. With 3% daily moves that adds about 0.5% to a 12-day long trade. The first three modes therefore set the average *price*.

`volatility_mode` applies to `mc_gbm_bb` and `mc_gbm`. The default, `adaptive`, averages the size of past moves with slowly fading weights: about a third of the weight lies on the last ten bars, and another third on the hundred before them. It allows for each hour's usual activity, for the gaps after nights and weekends, and for quiet weekends in markets that never close, and it scales to the hours ahead. Other values are `historical`, `ewma`, `robust`, `garch`, and `manual` with `sigma`, your own yearly volatility, such as `volatility_annualized` of [`forecast_volatility_estimate`](forecast/VOLATILITY.md#yearly-numbers). It stands for an average bar and is scaled to the hours ahead, too. The other models get the same hours: their history is adjusted to the time of day that lies ahead.

Volatility uses at least four weeks of bars (up to 40,320 on M1). The trend and the simulators learn from the last 2,000.

### Reach one price level

```bash
mtdata-cli forecast_barrier_prob EURUSD --timeframe H1 --horizon 12 --direction long --barrier 'kind=single_price,level=1.1000'
```

`prob_hit` is the chance to reach this level within the horizon, with the model of `mc_gbm_bb` (`closed_form`). `--direction` says which trade the level belongs to: a long trade needs the bid to get there, a short one the ask. It accepts the same trend and volatility settings.

### Far levels are reached more often than the model says

Real prices make large moves more often than any model with constant volatility. A **usual move** is `volatility_pct_per_bar` (standard detail) times the square root of the horizon. On past prices of 14 symbols, H1 with 12 bars:

| Distance of a level in usual moves | 0.5 | 1 | 1.5 | 2 | 2.5 | 3 |
|------------------------------------|-----|---|-----|---|-----|---|
| Reached according to `mc_gbm_bb` | 62% | 32% | 13% | 4.6% | 1.2% | 0.3% |
| Really reached | 62% | 33% | 16% | 8.3% | 4.0% | 2.1% |

M15 and D1 look alike. Within about one and a half usual moves you can take the odds at face value. A stop three usual moves away is not nearly as safe as it looks.

### Assumed and waiting entries

Pass `--entry '{"type":"hypothetical","price":45950,"spread":5}'` to either tool to assume a fill at that price. The spread is in price units, so a short trade is closed from 45,955. Do not pass another spread. Without one, the costs count as unknown.

A waiting order needs `expiry_bars`, the bars until it is cancelled:

```bash
mtdata-cli forecast_barrier_prob BTCUSD --direction short --entry '{"type":"sell_limit","price":45950,"expiry_bars":12}' --barrier 'unit=pct,take_profit=1,stop_loss=1.5' --horizon 8
```

It pays the spread of the present quote, unless you give another one in `entry`. `entry` and `spread_source` in the answer show which one was used.

Limits and stops for both sides work, and `invalidation_price` cancels the order at a level. The order fills at the first simulated close beyond its price, and `horizon` counts the bars after that. `prob_fill`, `prob_cancelled` and `prob_expired` add up to one. All odds and results only count orders that fill; `unconditional` contains the odds over all orders, and `ev_per_order` the average result of placing one.

These answers have no `recommendation`, because an assumed or waiting entry has no live price to judge. `verdict` and `ev_pct` say what the trade is worth, or `status_reason` and `best.ev` in a search.

### Does the answer depend on the stretch of history?

`--params "calibration_windows=[250,500,1000]"` repeats the answer with these numbers of past bars and grades the difference under `stability`: `stable`, `moderate`, `unstable` or `highly_unstable`. If TP and SL change places as the likelier one, the result is at least unstable. The search checks its best pair.

---

## Check the odds on past prices

### Validate probabilities on history

```bash
mtdata-cli forecast_barrier_backtest EURUSD --barrier 'unit=pct,take_profit=0.3,stop_loss=0.2' --horizon 12 --steps 60
```

At each of `steps` past closes, the model learns from the bars before it, as many as a live answer uses. The next `horizon` bars show what happened. Opening gaps through a stop fill at the open. If one bar reached both levels, `--same-bar-policy` decides: `sl_first` (default), `tp_first`, or `neutral`, which leaves such trades out and reports their number as `left_out_unknown_order`.

Trades are charged the broker's real spread at each entry, slippage of 0.2 basis points per fill, and the commission that your own past deals in the symbol show. Set `--spread-bps`, `--slippage-bps` or `--commission-bps-per-side` for your own figures. The other backtests use the same rules.

Read `brier_skill` first: above zero, the odds were better than the usual frequencies of the three outcomes so far. Lower `brier_score`, `log_loss` and `ece` (the gap between stated and observed frequencies) are better, and `reliability` shows that gap for each range of probabilities. `realized_ev_pct` is what the trades earned, `predicted_ev_pct` what the model expected. Treat fewer than 50 trades, or 20 in one range, as a hint only.

### Compare models before selecting one

`--method auto --params "selection_mode=walk_forward"` replays `mc_gbm_bb`, `bootstrap` and `mc_gbm` on the latest 60 outcomes and answers with the one that had the smallest error. `model_selection` holds the evidence. If it decides nothing, because there are too few bars or no model beat the usual frequencies, a warning says so and `mc_gbm_bb` answers. The bars that chose the model cannot test it as well, so keep later ones for that.

### How accurate the models are

| Method | Extra forecast error | Time per search |
|--------|----------------------|-----------------|
| `mc_gbm_bb` (default) | – | 0.02 s |
| `ensemble` (default members) | about 0 | 0.15 s |
| `garch` | +2% | 0.1 s |
| `heston` | +2% | 0.1 s |
| `mc_gbm` | +3% | 0.05 s |
| `hmm_mc` | +3% | 0.4 s |
| `jump_diffusion` | +4% | 0.05 s |
| `bootstrap` | +5% | 0.05 s |

The error compares each method's odds with what the market did next (average Brier score, a squared error for probabilities). The test used 14 forex, index, crypto and stock symbols from one broker, about 2,400 dates, and eight combinations of timeframe (M5 to D1) and horizon. Your symbol can differ, so [check it](#validate-probabilities-on-history). Times are for the default profile on a desktop computer.

---

## Settings of the search

Everything in this section goes into `--params`, except where an option is shown.

### Which levels are tried

| `--grid-style` | Levels |
|----------------|--------|
| `auto` (default) | `fixed` if you pass a limit, `volatility` otherwise |
| `volatility` | TP from `vol_min_mult` (0.5) to `vol_max_mult` (2) usual moves, SL from 0.8 times the nearest TP to `vol_sl_multiplier` (4) times that |
| `fixed` | Evenly from `tp_min` to `tp_max` and `sl_min` to `sl_max` |
| `ratio` | For each stop between `sl_min` and `sl_max`, targets from `ratio_min` (0.5) to `ratio_max` (4) times as far |
| `preset` | `--preset scalp`, `intraday`, `swing` or `position`: percentages for these styles, the same for every symbol |

You may pass only some of the limits. A missing one is taken from the usual range of the symbol. `tp_steps`, `sl_steps` and `ratio_steps` set how many levels are tried.

No level is closer than twice the costs (`min_barrier_multiplier`), or than `min_barrier_pct`, `min_barrier_pips` or `min_barrier_ticks`, whichever fits your `--mode`. Pairs that round to the same prices are tried once. `vol_window=100` measures the usual move over the last 100 bars only.

```bash
mtdata-cli forecast_barrier_optimize EURUSD --timeframe H1 --horizon 12 --mode pips --params "tp_min=20 tp_max=60 sl_min=15 sl_max=40"
mtdata-cli forecast_barrier_optimize EURUSD --timeframe H1 --horizon 12 --grid-style ratio --params "ratio_min=1.5 ratio_max=3 sl_min=0.1 sl_max=0.3"
mtdata-cli forecast_barrier_optimize EURUSD --timeframe H1 --horizon 12 --preset swing
```

`--search-profile` sets the effort:

| Profile | TP × SL levels (default grid) | With your limits | Paths of simulated methods | Extras |
|---------|-------------------------------|------------------|----------------------------|--------|
| `fast` | 4 × 6 | 4 × 4 | 5,000 | – |
| `medium` (default) | 7 × 9 | 7 × 9 | 10,000 | – |
| `long` | 18 × 20 | 41 × 51 | 20,000 | `refine` |
| `robust` | 6 × 8 | 6 × 6 | 2 × 5,000 | [all checks](#check-the-best-pair) |

`refine=true` tries finer steps around the best pair (`refine_radius`, `refine_steps`). `optimizer=optuna` lets the Optuna library choose `n_trials` pairs within the range, and `optuna_pareto=true` returns the pairs that are not beaten in all of `optuna_pareto_objectives`. The same seed gives the same result as long as `n_jobs` stays at 1.

### What “best” means

`--objective` ranks the pairs. The default is what you usually want:

| Objective | Ranks by |
|-----------|----------|
| `ev` (default) | Average result after costs, including trades closed at the horizon |
| `ev_per_bar` | `ev` divided by the average bars in the trade; favors quick trades |
| `utility` | Average growth of an account that puts its whole value into each trade; dislikes large losses |
| `kelly` | Average result over average squared result |
| `prob_tp_first`, `min_loss_prob`, `prob_resolve` | Most wins, fewest stops, or most trades that reach a level. None of them looks at the money |
| `edge` | Share of wins minus share of losses |
| `ev_cond`, `kelly_cond`, `profit_factor` | Only trades that reach a level |
| `robust_ev`, `worst_case_ev`, `stability_adjusted_ev`, `ev_lower_bound` | Results [under other assumptions](#check-the-best-pair) |

Whatever you rank by, `best` is the first pair in this order that is worth a look, and the verdict always rests on `ev`.

Three warnings about numbers that look better than they are:

- **`edge` and win rates.** A target nearer than the stop wins more often than it loses, even if the trade loses money. Do not compare symbols by them.
- **`kelly` is a leverage**: position value divided by equity at which an account would grow fastest, if the model were right. `15` means a position worth 15 times your equity. It is not a share of equity to risk, and small errors in the trend change it a lot. Size positions by the [risk per trade](TRADING_RISK.md) instead.
- **`ev_cond`, `kelly_cond`, `profit_factor` and `edge_vs_breakeven`** leave out trades that are closed at the horizon. If the target is nearer than the stop, those are mostly losing ones. For `profit_factor` and `min_loss_prob`, at least 20% of the trades must reach a level unless you set `min_prob_resolve`.

### Limits for a pair

| Setting | A pair must have |
|---------|------------------|
| `min_prob_win` | at least this chance to reach the target first |
| `max_prob_no_hit`, `min_prob_resolve` | at most this chance to reach neither level, or at least this one to reach any |
| `max_median_time` | half of the hits within this many bars; add `min_prob_resolve`, because it ignores trades that hit nothing |
| `rr_min`, `rr_max` | a target within these multiples of the stop |
| `--min-ev`, `--min-edge`, `--min-kelly` | at least this `ev`, `edge_vs_breakeven` or `kelly` (a leverage, so values like `1`) |

If no pair meets them, `status` is `no_candidates` and the reason names the limits in force. `--top-k 5` lists the best pairs, and `--candidate-filter all` includes those that are not viable.

### Average several models

`--method ensemble` scores every pair with each of its models and takes the median, or the average with `ensemble_agg=weighted_mean` and optional `ensemble_weights`. The default members are `mc_gbm_bb` and `heston`. Every larger combination was less accurate on past prices. `ensemble_agg=performance` sets the weights from recent outcomes. `member_metrics` (standard detail) shows what each model says about the best pair. An ensemble searches the grid only, without `refine`, Optuna or checks.

### Check the best pair

One setting for each question:

| Setting | Question | Where |
|---------|----------|-------|
| `enable_drift_stress` | What if the trend is weaker or stronger? (`drift_stress_multipliers`) | `checks.drift_stress` |
| `enable_sensitivity_analysis` | What if one level is 10 or 20% nearer or farther? | `checks.sensitivity_analysis` |
| `enable_oos_validation` | What did the same search choose at past closes, and what happened next? (`oos_folds`, `oos_holdout_bars`) | `checks.walk_forward_oos` |
| `boundary_expansion` (up to 0.5) | Is there a better pair just outside the range? | `boundary_analysis`: `better_beyond` |

`statistical_robustness=true` turns on the first three. If the pairs chosen at past closes lost money on average, the recommendation becomes `avoid`. A handful of past trades rarely proves anything, which `realized_ev_se` shows.

Robust objectives need one of `mc_gbm_bb`, `mc_gbm` and `bootstrap`. They score each pair with the usual assumptions, twice the costs, 25% more volatility, shorter stretches of history (`calibration_windows`) and no trend. `robust_ev` is the average of these cases minus `robust_penalty` times their spread. `worst_case_ev` is the lowest of them, without the case of no trend, which always loses the costs. `stability_adjusted_ev` is `robust_ev`, marked down if neighboring pairs do worse. `ev_lower_bound` is `ev` minus 1.96 standard errors, which only differs for simulated methods. `--search-profile robust` ranks by `robust_ev` and runs all checks.

```bash
mtdata-cli forecast_barrier_optimize EURUSD --timeframe H1 --horizon 12 --search-profile robust
mtdata-cli forecast_barrier_optimize EURUSD --timeframe H1 --horizon 12 --params "enable_oos_validation=true oos_folds=8"
```

In Python, the same settings are keyword arguments:

```python
from mtdata.forecast.barriers_optimization import forecast_barrier_optimize

result = forecast_barrier_optimize("EURUSD", "H1", 12, enable_drift_stress=True, slippage_bps=0.4)
```

## More detail in the answer

`--detail standard` adds the ten best pairs that are worth a look (`--candidate-filter all` for the ten best of all), the odds without a trend (`odds_without_trend`), times (`time_to_tp_bars` and `time_to_sl_bars`, or `t_hit_tp_median` and `t_hit_sl_median` of a searched pair, all in bars), and what to try next (`remediation`). `--detail full` lists all of them with every number, the chance to have reached each level by each bar (`tp_hit_prob_by_t`, `sl_hit_prob_by_t`), and the parameters that a simulator learned (`model_parameters`).

`execution_blockers` lists what stands in the way of a live trade, such as an old quote. The recommendation is then `avoid`, whatever the numbers say.

---

## Recipes

**A quick trade on M5.** Costs matter most here, because a usual move is small. Ask for the search with your real costs and look at `ev_without_trend` first: it is the head start that the market has.

```bash
mtdata-cli forecast_barrier_optimize EURUSD --timeframe M5 --horizon 12 --commission-bps-per-side 0.3 --slippage-bps 0.2
```

**A swing trade on gold.** Compare the default with the model that lets volatility change, and check the hit times:

```bash
mtdata-cli forecast_barrier_optimize XAUUSD --timeframe H4 --horizon 60 --method ensemble --detail standard
```

**A jump that you can describe**, such as earnings. State how often it comes per bar and how large it is:

```bash
mtdata-cli forecast_barrier_prob AAPL --timeframe D1 --horizon 5 --method jump_diffusion --barrier 'unit=pct,take_profit=6,stop_loss=4' --params "jump_lambda=0.2 jump_mu=0 jump_sigma=0.05"
```

**Many symbols.** Compare `best.ev` with `best.ev_without_trend`, not `edge`. The symbols that remain need a reason of your own.

```bash
for pair in EURUSD GBPUSD USDJPY AUDUSD; do
  mtdata-cli forecast_barrier_optimize $pair --timeframe H4 --horizon 30 --json
done
```

## Common pitfalls

| What goes wrong | What to do |
|-----------------|------------|
| Most trades end without reaching a level | Look at `prob_no_hit`. Set `max_prob_no_hit=0.3`, use nearer levels or a longer `--horizon` |
| Every search says `non_viable` | That is the usual state of a market. See [what decides whether a trade pays](#what-decides-whether-a-trade-pays) |
| Filtered prices look easier to trade | The barrier tools always use real prices. Smoothed ones move less, so the odds of reaching a level would be wrong |
| A stop looks almost impossible to hit | See [far levels](#far-levels-are-reached-more-often-than-the-model-says) |
| Too little history | The default model needs the least. A week of bars lets it learn the hours of the day |
| Ticks and pips get mixed up | `ticks` are the broker's price steps. Use `pips` for forex distances |

---

## Further reading

- [FORECAST.md](FORECAST.md) - General forecasting documentation
- [SAMPLE-TRADE.md](SAMPLE-TRADE.md) - Example trading workflows
- [TROUBLESHOOTING.md](TROUBLESHOOTING.md) - Troubleshooting

---

*Last updated: 2026-12-24*
