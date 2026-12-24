# End-to-end research loop

**Audience:** User

A compact **command recipe** for the full mtdata research loop: discover methods → fetch data → add context → forecast → size risk → validate. Prefer this when you already know the CLI; if you want narrative “why each step,” start with [SAMPLE-TRADE.md](SAMPLE-TRADE.md).

**Related:** [Setup](SETUP.md) · [CLI](CLI.md) · [Sample trade](SAMPLE-TRADE.md) · [Forecasting](FORECAST.md)

**Assumptions**

- MetaTrader 5 is running and logged in
- You call tools via `mtdata-cli <command> ...`
- Swap `EURUSD` / `H1` for your market

Tip: add `--json` when you want structured output for scripts or agents.

---

## 1) Discover what’s available

Forecast methods + availability (optional libraries show up here):

```bash
mtdata-cli forecast_list_methods --json
```

Forecast model spaces:

```bash
mtdata-cli forecast_list_library_models native --json
mtdata-cli forecast_list_library_models statsforecast --json
mtdata-cli forecast_list_library_models sktime --json
mtdata-cli forecast_list_library_models pretrained --json
```

Indicators:

```bash
mtdata-cli indicators_list --limit 50
mtdata-cli indicators_describe rsi --json
```

---

## 2) Inspect symbol and fetch candles

```bash
mtdata-cli symbols_list --limit 20
mtdata-cli symbols_describe EURUSD --json
mtdata-cli data_fetch_candles EURUSD --timeframe H1 --limit 300 --json
```

Optional liquidity snapshot. This requires `MTDATA_ENABLE_MARKET_DEPTH_FETCH=1` and broker support for Level 2/DOM data:

```bash
mtdata-cli market_depth_fetch EURUSD --spread true --json
```

`--spread` is a Boolean output switch. It computes spread prices in symbol price
units and, where metadata permits, also reports points, pips, and basis points
from the DOM or fallback bid/ask quote.

---

## 3) Prepare data: indicators + denoise

Compute a few indicators:

```bash
mtdata-cli data_fetch_candles EURUSD --timeframe H1 --limit 1500 --indicators "ema(20),ema(50),rsi(14),macd(12,26,9)" --json
```

Denoise before indicators (smoother inputs):

```bash
mtdata-cli data_fetch_candles EURUSD --timeframe H1 --limit 1500 --indicators "rsi(14),ema(50)" --denoise ema --denoise-params "columns=close,when=pre_ti,alpha=0.2,keep_original=true" --json
```

Denoise after indicators (smoother signals):

```bash
mtdata-cli data_fetch_candles EURUSD --timeframe H1 --limit 1500 --indicators "rsi(14)" --denoise ema --denoise-params "columns=rsi_14,when=post_ti,alpha=0.3,keep_original=true" --json
```

---

## 4) Price forecasts

The default is the average of three simple methods, with a range that holds in nine out of ten
cases:

```bash
mtdata-cli forecast_generate EURUSD --timeframe H1 --horizon 12 --json
```

What followed the past stretches that look most like the latest one:

```bash
mtdata-cli forecast_generate EURUSD --timeframe H1 --horizon 12 --library native --method analog --json
```

Optional: how busy the market will be, from a [foundation model](forecast/METHODS.md#foundation-models-pretrained):

```bash
mtdata-cli forecast_generate EURUSD --timeframe H1 --horizon 24 --method chronos3 --target-spec column=tick_volume --json
```

Optional: a range of outcomes from simulated calm and wild market phases:

```bash
mtdata-cli forecast_generate EURUSD --timeframe H1 --horizon 12 --library native --method hmm_mc --json
```

---

## 5) Volatility forecast (risk sizing)

The default suits most uses. It allows for the time of day and needs no settings:

```bash
mtdata-cli forecast_volatility_estimate EURUSD --timeframe H1 --horizon 12 --json
```

For a second opinion, average it with two other good methods:

```bash
mtdata-cli forecast_volatility_estimate EURUSD --timeframe H1 --horizon 12 --method ensemble --json
```

`volatility_horizon` is the size of a normal move over the whole horizon. See
[forecast/VOLATILITY.md](forecast/VOLATILITY.md) for what that means for stops and targets.

---

## 6) Barrier analytics (TP/SL planning)

Barrier probabilities (TP/SL odds within the horizon):

```bash
mtdata-cli forecast_barrier_prob EURUSD --timeframe H1 --horizon 12 --barrier '{"kind":"tp_sl","unit":"pct","take_profit":0.5,"stop_loss":0.3}' --json
```

Barrier optimization (search a TP/SL grid):

```bash
mtdata-cli forecast_barrier_optimize EURUSD --timeframe H1 --horizon 12 --json
```

Interpretation shortcuts:

- `recommendation` and the sentence next to it say what the numbers mean.
- `ev` (or `ev_pct` for one pair) is the average result after costs. `ev_without_trend` shows that every pair loses
  the costs if the price has no trend.
- A high chance to reach the target first is no advantage by itself. Near targets always have one.

---

## 7) Regime detection (gatekeeper)

Change-points (BOCPD):

```bash
mtdata-cli regime_detect EURUSD --timeframe H1 --fetch-limit 1500 --method bocpd --threshold 0.6 --lookback 300 --json
```

Regime labels (HMM):

```bash
mtdata-cli regime_detect EURUSD --timeframe H1 --fetch-limit 1500 --method hmm --params "n_states=3" --lookback 300 --json
```

---

## 8) Quick backtest (sanity check)

Would any of these methods have been better than assuming that the price stays where it is?
The `recommendation` in the answer tells you (see [Backtesting](forecast/BACKTESTING.md)):

```bash
mtdata-cli forecast_backtest_run EURUSD --timeframe H1 --horizon 12 --methods "theta sf_autoets analog" --json
```

---

## 9) Pattern detection (optional context)

Candlestick patterns:

```bash
mtdata-cli patterns_detect EURUSD --timeframe H1 --mode candlestick --lookback 500 --robust-only true --json
```

Classic chart patterns:

```bash
mtdata-cli patterns_detect EURUSD --timeframe H1 --mode classic --lookback 800 --json
```

Harmonic Fibonacci-ratio patterns:

```bash
mtdata-cli patterns_detect EURUSD --timeframe H1 --mode harmonic --lookback 800 --json
```

Bill Williams fractal price-structure levels:

```bash
mtdata-cli patterns_detect EURUSD --timeframe H1 --mode fractal --lookback 300 --json
```

Volume-profile structure levels from bounded tick data:

```bash
mtdata-cli volume_profile_levels EURUSD --start "2026-01-07" --end "2026-01-08" --source auto --price-source mid --bucket-points 10 --json
```

Equivalent H1 lookback form:

```bash
mtdata-cli volume_profile_levels EURUSD --timeframe H1 --lookback 168 --source auto --price-source mid --bucket-points 10 --json
```

Combine the two by opting fractal detection into volume-profile confluence:

```bash
mtdata-cli patterns_detect EURUSD --timeframe H1 --mode fractal --lookback 300 --config '{"volume_profile":true,"volume_profile_tolerance_points":25}' --json
```

`volume_profile_levels` returns POC, VAH, and VAL. The defaults admit up to one
day and 50,000 raw ticks; `source=auto` falls back to an explicitly labeled M1
bar approximation for larger windows. Broker FX volume is usually tick
activity, not exchange-traded volume.

---

## 10) Combine signals into a decision (simple recipe)

A pragmatic decision checklist:

- Forecast direction: do multiple methods agree on the sign of the next `horizon` bars?
- Volatility: is projected volatility within your risk budget?
- Regime: are you trading in a regime your strategy is designed for?
- Barriers: which trend does the TP/SL pair need to pay its costs, and do you have a reason to expect it?
- Patterns: do detections support or contradict the idea (optional)?

---

## Appendix: Troubleshooting

See [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

---

## See Also

- [CLI.md](CLI.md) — Full command reference
- [FORECAST.md](FORECAST.md) — Forecasting methods guide
- [TEMPORAL.md](TEMPORAL.md) — Session and seasonal analysis
- [BARRIER_FUNCTIONS.md](BARRIER_FUNCTIONS.md) — Barrier optimization deep dive
- [SAMPLE-TRADE.md](SAMPLE-TRADE.md) — Guided trade workflow
