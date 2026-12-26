# Advanced forecast-to-trade playbook

**Audience:** User

Builds on the [basic sample trade](SAMPLE-TRADE.md) (one barrier pair via
`forecast_barrier_prob`) with a look at the **market regime**, **tested forecast ranges**,
**HAR-RV volatility**, **a search for TP/SL levels**, and **disciplined
risk/execution gates**. Modular by design: run each block, inspect the output,
and only continue when your own thresholds (calibrated via backtests) say so.

**Not financial advice.** Use a demo account for any execution steps. See [TRADING_SAFETY.md](TRADING_SAFETY.md).

**Dense terms used below:** [Regime](GLOSSARY.md#regime) · [HAR-RV](GLOSSARY.md#har-rv-heterogeneous-autoregressive-realized-volatility) · [Conformal](GLOSSARY.md#conformal-intervals) · [Kelly](GLOSSARY.md#kelly-criterion) · [VaR](GLOSSARY.md#var-value-at-risk) · [Edge](GLOSSARY.md#edge)

**Related:** [Sample trade](SAMPLE-TRADE.md) · [CLI](CLI.md) · [Barriers](BARRIER_FUNCTIONS.md) · [Regimes](forecast/REGIMES.md) · [Glossary](GLOSSARY.md)

## Assumptions

| Item | Value |
|------|--------|
| Symbol / timeframe | EURUSD / H1 |
| Horizon | 12 bars (~half day) |
| Interface | `mtdata-cli <tool> ... --json` |

---

## 0) Safety and hygiene

- Skip high-impact news windows (for example ±60 minutes around CPI, NFP, FOMC).
- Enforce a daily loss cap (for example 1–2× average daily VaR) and a per-trade risk cap (for example 0.25–1.0% of equity).
  `mtdata-cli trade_var_cvar_calculate --json` gives the daily VaR of your open positions as `summary.var`.
- Consider a spread/liquidity filter (for example spread under 1.5× median) before entry.

---

## 1) Is the market calm or volatile?

Volatile phases need smaller positions and wider stops, and a change of volatility makes older plans wrong.

1.1 Now, compared with the last 500 bars

```bash
mtdata-cli regime_detect EURUSD --timeframe H1 --json
```

- `current_regime.label` is `calm`, `normal` or `volatile`. Reduce the size in a `volatile` market.
- `trend.direction` is `none` unless the price went further than random steps do. It is no reason to trade by itself:
  such trends went on in only half of the cases.

1.2 The last change

```bash
mtdata-cli regime_detect EURUSD --timeframe H1 --method bocpd --json
```

- If `current_regime.since` is only a few dozen bars ago, check stops, targets and forecasts that you made before.

Optional: calm and volatile phases, and how long they usually last

```bash
mtdata-cli regime_detect EURUSD --timeframe H1 --method hmm --json
```

---

## 2) Realized Volatility & Risk Budget (HAR‑RV)

Measure recent moves with M5 bars, then forecast the next 12 hours.

```bash
mtdata-cli forecast_volatility_estimate EURUSD --timeframe H1 --horizon 12 --method har_rv --json
```

- `expected_move` is the usual size of the move over these 12 hours, in units of the price.
- Compare it with the default method (omit `--method`). If the two differ by much, use the larger one for stops.
- Risk budget: set per‑trade risk ≤ min(0.7× daily VaR, fixed cap). Use `expected_move` to set realistic TP/SL and lot size.
  To see the daily VaR with a trade that you only plan, add it to `portfolio_risk_decompose` as `--proposed-trade`.

---

## 3) Denoise + Quick Technical Context

Pull data with light denoising and a few TIs for situational awareness (no heavy feature stacks in this flow).

```bash
mtdata-cli data_fetch_candles EURUSD --timeframe H1 --limit 300 --indicators "ema(20),ema(50),rsi(14),macd(12,26,9)" --denoise ema --denoise-params "alpha=0.2" --json
```

- Context: price vs EMA(20/50), RSI near extremes, MACD momentum slope.
- Gate: prefer longs if price > EMA(20)>EMA(50).

---

## 4) Forecast with a tested range

Every forecast has a range. This command also checks how well that range held for up to 200 past
forecasts of the same method, and corrects its width:

```bash
mtdata-cli forecast_conformal_intervals EURUSD --timeframe H1 --method fourier_ols --horizon 12
```

- `range_check.inside_pct` should be close to `expected_pct`: 87 to 92% are normal for a 90% range.
  If it is far off, expect surprises.
- Do not look for a direction here. The present price always lies inside the usual range, so the
  trade needs another reason. See [How sure is a forecast?](forecast/UNCERTAINTY.md#direction)
- Use the range to judge distances: a target far outside is out of reach in most cases.

---

## 5) Barrier Analytics

5.1 Optimize the TP/SL grid

```bash
mtdata-cli forecast_barrier_optimize EURUSD --timeframe H1 --horizon 12 --commission-bps-per-side 0.3 --slippage-bps 0.2 --params "refine=true" --top-k 5 --json
```

- The search range scales to how far the price usually moves over the horizon. To set it
  yourself, add `tp_min`, `tp_max`, `sl_min` and `sl_max` to `--params`.
- Read `recommendation` and `status_reason` first. `non_viable` is the usual answer: levels cannot make
  a trade pay, only a move in your direction can. `trend.needed_pct_per_bar` says how large it has to be.
- Keep the default objective, `ev`. Use `min_prob_win`, `max_prob_no_hit` and `max_median_time` (bars) in
  `--params` to exclude pairs that you would not trade.

5.2 TP/SL odds for the chosen combo

```bash
mtdata-cli forecast_barrier_prob EURUSD --timeframe H1 --horizon 12 --barrier '{"kind":"tp_sl","unit":"pct","take_profit":0.4,"stop_loss":0.8}' --json
```

5.3 Were such odds right in the past?

```bash
mtdata-cli forecast_barrier_backtest EURUSD --timeframe H1 --horizon 12 --barrier 'unit=pct,take_profit=0.4,stop_loss=0.8' --steps 60
```

- A `brier_skill` above zero means that the odds were better than the usual frequencies.
  `realized_ev_pct` is what these trades earned after your broker's costs.

---

## 6) Labeling & Threshold Calibration (Optional but Recommended)

[Triple‑barrier labels](forecast/UNCERTAINTY.md#what-came-after-each-past-bar) say for each past bar whether the target or
the stop came first. Use them to judge entries and to train models.

```bash
mtdata-cli labels_triple_barrier EURUSD --timeframe H1 --lookback 5000 --horizon 12 --barrier unit=pct,take_profit=0.4,stop_loss=0.8 --detail full --limit 5000 --json
```

`--lookback` says how many bars are labeled, and `--limit` how many labels are listed.

- Use a development window to choose entry thresholds, then evaluate the fixed
  rule on later held-out data. In-sample precision/recall is a development
  diagnostic, not evidence that the rule will generalize.

---

## 7) Position Sizing & Execution

- Position size: use `trade_risk_analyze` with fixed-fraction sizing and an
  explicit stop to translate an account-currency risk budget into broker lots.
  The `kelly` of the search is a leverage under its model, not a share of equity to risk.
  Portfolio VaR and forecast ranges are additional risk context;
  they do not replace the entry-to-stop loss calculation.
- Stops & targets:
  - TP/SL from optimizer; time stop at horizon if neither is hit.
  - Optional partial TP at 0.5×TP; move stop to breakeven.
- Costs: the spread is in the odds already. If you do not pass commission and slippage, the search takes the average
  commission of your own past deals in the symbol and 0.2 basis points of slippage per fill.
- If you convert a plan into a live order, start with `trade_place --dry-run true` and review the CLI trade controls (`--require-stop-loss`, `--magic`, `--expiration`) before removing the preview. The unprotected-position close fail-safe is always enabled.

---

## 8) Backtest & Walk‑Forward Checks

1) Rolling backtest for chosen forecast method(s)

```bash
mtdata-cli forecast_backtest_run EURUSD --timeframe H1 --horizon 12 --methods "theta fourier_ols" --json
```

Use a method for direction only if `recommendation.beats_benchmark` is `true`. The
trades in this test start at the next bar's open, pay your broker's real costs and
end after 12 bars without a stop loss, so they do not validate the TP/SL strategy
above. See [Test a forecast method](forecast/BACKTESTING.md).

2) Stress-test entry thresholds
- Choose thresholds on the development sample, then validate the fixed rule
  chronologically with costs (see [Test a trading rule](STRATEGY_TESTING.md)).
  Do not describe a winning in-sample sweep as walk-forward evidence.

---

## 9) Trade Plans (Examples)

Plan A – Breakout with pullback filter
- Gates: no change of volatility in the last days, price>EMA(20)>EMA(50), target not far outside the forecast range; assess the pivot separately.
- Targets: TP=0.40%, SL=0.80% (from optimizer); time stop at 12 bars.
- Size: fixed-fraction entry-to-stop risk sized by `trade_risk_analyze`, within account caps; use HAR-RV and portfolio VaR as additional context.

Plan B – Mean‑reversion in a range (reduced size)
- Gates: `trend.direction` is `none`, the market is not `volatile`; RSI>70 near R1 or <30 near S1.
- Smaller size; tighter SL and 0.20–0.30% TP. Inspect payoff-weighted results after costs, including no-hit outcomes; a positive TP-minus-SL probability difference alone is insufficient.

---

## 10) Monitoring & Drift Handling

- Ask `regime_detect` twice per session; reduce the size if the market has become `volatile`.
- Refresh HAR‑RV daily (intraday M5 RV aggregation).
- Re‑grid the barrier optimizer monthly. Forecast ranges adapt by themselves.
- Track realized vs. forecast errors; trigger re‑training on degradation.

---

## TL;DR – Advanced Flow

1) Check whether the market is calm or volatile, and whether that has just changed.
2) Calibrate risk with HAR‑RV; set budget.
3) Denoise + quick TI context (EMA/RSI/MACD).
4) Forecast with a tested range; compare your target with it.
5) Search for TP/SL levels; check the odds on past prices.
6) (Optional) Label history with triple‑barrier; tune thresholds.
7) Preview with fixed-fraction sizing, account risk caps, a time stop, and costs.
8) Walk‑forward checks; adjust thresholds and monitoring cadence.

---

## See Also

- [SAMPLE-TRADE.md](SAMPLE-TRADE.md) — Basic workflow (start here if new)
- [FORECAST.md](FORECAST.md) — Forecasting methods guide
- [BARRIER_FUNCTIONS.md](BARRIER_FUNCTIONS.md) — Barrier analytics reference
- [forecast/REGIMES.md](forecast/REGIMES.md) — Calm and volatile markets
- [forecast/VOLATILITY.md](forecast/VOLATILITY.md) — Volatility estimation methods
- [forecast/UNCERTAINTY.md](forecast/UNCERTAINTY.md) — The range around a forecast
