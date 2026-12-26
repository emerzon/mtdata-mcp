# Sample trade in the Web UI

**Audience:** User

Same research questions as [SAMPLE-TRADE.md](SAMPLE-TRADE.md), answered with
the chart workspace instead of the command line. Still a **research example**,
not financial advice. Use a demo account.

**Dense terms:** [EMA / RSI / MACD](GLOSSARY.md#moving-average) · [Pivot points](GLOSSARY.md#pivot-points) · [Volatility](GLOSSARY.md#volatility) · [Theta](GLOSSARY.md#theta-method) · [Barrier](GLOSSARY.md#barrier)

**Related:** [Web UI tour](WEBUI.md) · [CLI walkthrough](SAMPLE-TRADE.md) · [Advanced playbook](SAMPLE-TRADE-ADVANCED.md) · [Glossary](GLOSSARY.md)

You will need the UI running: [WEBUI.md](WEBUI.md#you-will-need).

### Fast path

Click **Idea**, leave the defaults, and compose. You get the entry, target, stop, volume and costs of a purchase and of a sale, and their lines appear on the chart. Choose long or short, and the order is checked as well. It cannot be placed from here. Details: [TRADE_IDEAS.md](TRADE_IDEAS.md).

The numbered steps below still show the same questions on the chart and in dedicated panels.

---

## 1. Recent prices and a few indicators

1. Set symbol `EURUSD` and timeframe `H1`.
2. Confirm candles appear (about 200 bars is plenty — scroll left if you want more history).
3. Open **Indicators** and click **Sample trade**. That draws EMA 20 and EMA 50
   on the candles, plus RSI 14 and MACD in their own panes — the same set as
   the CLI guide. You can also tick them one by one. The choice is remembered
   for this symbol and timeframe.

**How to read it:** price above both moving averages often means short-term
strength. RSI near 70 is “stretched up,” near 30 is “stretched down.” None of
that is an order.

---

## 2–3. Daily range and pivot levels

1. Switch timeframe to `D1` for a moment if you want to *see* the daily
   candles, then switch back to `H1` for the working chart.
2. Open **Levels** and switch on **Pivots** (classic is the default).
3. Optionally switch on **Support / Resistance**.

Pivots are formula levels. On an hourly chart they come from yesterday’s high,
low, and close, so the lines are called **Day PP**, **Day R1** and so on. Price
sitting just under the first resistance and above the pivot is a common “test
this level” picture — not a signal by itself.

---

## 4. How far might price travel?

Open **Forecast** → **Volatility**. Keep method `adaptive` and horizon `12` on H1
(about half a day), and press **From Now**.

The number is a typical swing size, not a promise. Use it so targets and stops
are not wildly smaller or larger than normal movement.

---

## 5. A simple price forecast

**Forecast** → **Price**. Keep method `ensemble`, horizon `12` and quantity
`price`, and press **Full Forecast**. A forecast line overlays the chart.

The ensemble is the average of three simple methods, theta among them. The CLI
guide takes theta alone, so its numbers differ a little. Treat the path as “one
plausible sketch” and look at the range around it: nine out of ten prices
[end inside](forecast/UNCERTAINTY.md).

---

## 6. Odds for one take-profit / stop-loss pair

In **Tools**, run `forecast_barrier_prob` with a modest pair, for example
take-profit `0.40` and stop-loss `0.60` percent, direction `long`, horizon `12`.

Read three probabilities:

- hit the profit target first
- hit the stop first
- hit neither before time runs out

`verdict` puts them together with the costs in one sentence. Expect `avoid` most of the
time: without a trend, every pair of levels loses its costs.

That is enough for the beginner path. Searching a full grid with
`forecast_barrier_optimize` (refine, Kelly, constraints) belongs in
[SAMPLE-TRADE-ADVANCED.md](SAMPLE-TRADE-ADVANCED.md).

---

## Putting it together

Combine structure (pivots), typical movement (volatility), a baseline forecast,
and one barrier pair into a *hypothesis*. Preview any order with dry-run on a
demo account. Do not run `wait_event` or live `trade_place` from this page’s
happy path.

Next: [SAMPLE-TRADE.md](SAMPLE-TRADE.md) for the same steps as copy-paste CLI,
or [TRADING_SAFETY.md](TRADING_SAFETY.md) if you move toward execution.
