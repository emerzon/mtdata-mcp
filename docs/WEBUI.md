# Chart workspace (Web UI)

**Audience:** User

Open a local website, pick a market, and look at candles, levels, and a simple
forecast — without using the command line.

A **candle** is one bar on the chart: open, high, low, and close for a chosen
time slice (for example one hour). This page is read-only until you open
**Tools** and run a trading command on purpose.

**Dense terms:** [Bid / ask / spread](GLOSSARY.md#bidask-and-spread) · [Timeframe](GLOSSARY.md#timeframe-and-candles-bars) · [Pivot points](GLOSSARY.md#pivot-points) · [Support and resistance](GLOSSARY.md#support-and-resistance) · [Dry-run](GLOSSARY.md#dry-run)

**Related:** [Setup](SETUP.md) · [Sample trade in the UI](SAMPLE-TRADE-WEBUI.md) · [Tools catalog](CLI.md) · [Trading safety](TRADING_SAFETY.md) · [Web API reference](WEB_API.md) (Operator)

---

## You will need

1. MetaTrader 5 running and logged in (a **demo** account is the safe start).
2. The web extra if you installed only the lean package: `pip install -e ".[web]"`.
3. A one-time frontend build, then the API:

```bash
cd webui
npm ci
npm run build
cd ..
mtdata-webapi
```

Then open [http://127.0.0.1:8000/app/](http://127.0.0.1:8000/app/).

Run `mtdata-webapi` from the repository root, or set `WEBUI_DIST_DIR` to an
absolute path. If `webui/dist` is missing, the API still starts and `/app` shows
an enablement page with these same build steps — not a blank error.

For day-to-day UI development, `cd webui && npm run dev` serves the site on
port 5173 and forwards `/api` to the API on port 8000.

---

## First five minutes

1. **Pick a symbol** in the toolbar search (try `EURUSD`).
2. **Pick a timeframe** (start with `H1` — one bar per hour).
3. Wait for candles to draw. The status chip shows whether the API and
   MetaTrader 5 are ready.
4. The chart updates by itself, and the latest price stands at its right edge. To freeze it,
   switch **Live** off under **Lines**.
5. Click **Forecast**, leave the defaults, and press **Full Forecast**. A line and
   its range appear on the chart, and stay until you remove them or run another one.

You can stop there. That is already a full research glance.

Optional sixth step: click **Idea**, leave the defaults, and compose. You see what a
purchase and a sale would look like, and the chart draws their entry, target, and stop.
This is not an order.

---

## What the toolbar does

| Control | What it is for |
|---------|----------------|
| Symbol search | Choose the instrument MetaTrader 5 knows (EURUSD, XAUUSD, …). |
| Timezone | How times are *shown*: on your computer's clock (**Local**), the broker's (**Exchange**), or in UTC. Bars of a day and longer always carry the date of the broker's day. |
| Timeframe | How big each candle is (`M5`, `H1`, `D1`, …). |
| Reload | Fetch the chart again. |
| Levels | Switches price levels on and off: pivots, support and resistance, zones where several kinds of levels meet (**Confluence**), the prices with the most trading (**Volume profile**), and your own positions and orders, which you cannot change here. Pivots come from the last day, or on a daily chart from the last week. **Period** chooses another one, and the lines name it: “Day R1”. All levels are read again when a bar closes. A profile line “from M1 bars” is an estimate from one-minute bars. |
| Indicators | Overlay moving averages on price and open RSI / MACD / volume panes. Start with **Sample trade** for EMA 20/50, RSI 14, and MACD. These are research overlays, not signals. |
| Lines | Adds the **Bid** (the price at which you can sell), the **Ask** (the price at which you can buy), or the last trade, if your broker sends one. **Live** switches the updates off and on. |
| Filter | Smooths the prices so that structure is easier to see. This changes the *display*, not your broker history. |
| Forecast | Side panel for price forecast, volatility (“how far might it move?”), and a rolling backtest. |
| Idea | Puts a trade into numbers: stop, target, size, costs, odds, and what speaks against it. Draws the levels on the chart, in grey if the idea was refused. Cannot place an order. [More](TRADE_IDEAS.md) |
| Watch | Your own list of symbols, each with its price, its change since yesterday's close (“today”), and its spread. “old quote” means that no new price has come for more than a minute. While a market is closed, you see the last close and the change of the last trading day. If a symbol has no data, its row says why. Above it stand your equity, your open positions, and two headlines and the next economic release for the symbol on the chart. Click a row to load the chart; Compose opens a trade idea. |
| Tools | Search-and-run form for the full tool list (news, reports, orders, …). |
| Auth | Paste the server's `WEBAPI_AUTH_TOKEN`. It is required for mutation-capable Tools calls, including dry-run previews. It stays in this tab’s memory and clears on reload. |

On a narrow screen, some controls stand behind **More**. Panels open beside the chart,
and on a phone over it. Press Escape or the button again to close them. Results stay.

This browser remembers what you have set: the timeframe, clock, lines and levels for all
symbols, and the indicators, the filter and the forecast settings for each symbol and
timeframe.

---

## Forecast panel

Three tabs:

- **Price** — “where might the next bars go?” Start with the default method.
- **Volatility** — “how large are typical swings?” Start with `adaptive`. The result
  shows the usual size of the move in percent, and next to it in units of the price. About
  two of three times, the price ends within this distance.
- **Backtest** — “would this method have been useful in the past?” Leave **Test points**
  and **Spacing** blank. The first line of the result says whether any method was reliably
  better than assuming that the price stays where it is. Usually none was
  ([why](forecast/BACKTESTING.md#read-the-answer)).

**From Anchor** answers what a method would have said in the past. Click a candle, which
sets the anchor, and press the button. For prices, a line at the bottom of the chart tells
how the forecast compares with the bars since then.

Leave **Advanced Options** closed at first. There you set the history, the range, a filter
and the parameters of the method. For another library or a stored model, use
`forecast_generate` under **Tools**.

Forecasts are estimates, not guarantees. Pair them with [barriers](BARRIER_FUNCTIONS.md)
and [risk](TRADING_RISK.md) before you size a trade.

---

## Tools runner

**Tools** lists the same catalog as the CLI and MCP. Search by name or category,
fill the form, and run. The form starts with the symbol and the timeframe of the chart.
Its fields have the names of the parameters, and grey text is the default. If a value does
not fit, the field says why.

- `trade_idea_compose` plans a trade and has the order checked. It does not need confirm and cannot place an order.
- Research tools (candles, news, forecasts, reports) do not need a confirm tick.
- Mutation-capable order/model/task tools require `WEBAPI_AUTH_TOKEN` on the
  server and the same value in **Auth**, including for dry-run previews.
- A few tools that delete or cancel something ask for a tick before they run.
  Every change of a field clears it.
- An answer disappears when you change a field, because it belonged to the old settings.

### Orders

`trade_place`, `trade_modify`, and `trade_close` start as a **preview**, which sends
nothing. Prefer a demo account, and read [Trading safety](TRADING_SAFETY.md) first.
To send a request for real:

1. Press **Preview** and read what it says.
2. Set **dry_run** to `false`. The box above the button now names the account, and says
   whether it is a demo or a real one.
3. Tick the box and press **Send live**. The button works only after a preview of exactly
   the same settings.

What became of the request stands at the top of the page until you press **I have seen
this**, even if you close the panel meanwhile. The form is back at preview then.

If the answer gets lost, your order may have been carried out all the same. Look at your
positions and orders first, then press **Ask again** on the same day. The server says what
became of the request, and does not carry it out twice. A request that never arrived is
sent then. If the server cannot tell yet, the message stays, and you can ask once more. The page
keeps to the same key when you send the same order again, so that it cannot go out twice. If you
are sure that it was not carried out, enter a text of your own under **idempotency_key** first.

### Do not run these from the browser

| Tool | Why | Use instead |
|------|-----|-------------|
| `wait_event` | It can **block** for a long time waiting for a candle close or a fill. | [CLI / MCP wait guide](WAIT_EVENT.md) |
| `forecast_tune_optuna`, `forecast_tune_genetic` | They can run longer than an HTTP request and have no progress bar here. | `forecast_optimize_hints` with one timeframe, or CLI or MCP |

---

## If something looks empty

| What you see | What to try |
|--------------|-------------|
| Enablement page instead of a chart | Build the UI (`npm run build` in `webui/`) and restart `mtdata-webapi`. |
| “This page and the server come from different versions” | After an update, build the UI again, restart `mtdata-webapi` and reload the page. |
| Connection chip is not ready | MetaTrader 5 must be running and logged in. See [Troubleshooting](TROUBLESHOOTING.md#web-ui). |
| No candles after picking a symbol | Add the symbol to Market Watch in MetaTrader 5, then reload. |
| A message on the chart | The rest of the chart can still work. The message says what is wrong, or since when there are no updates. The page tries again by itself. **×** puts messages away. |
| “Market closed since …” | The chart shows the last prices until the market opens again. |
| “No new quote since …” | The market should be open, but nobody trades, or it has a break. The line goes with the next price. If it stays, look whether MetaTrader 5 shows newer prices. |
| “No commission is charged …” | mtdata learns it from your past deals in the symbol, and found none. Enter what your broker charges in **Idea**, or in **Backtest** under **Advanced Options**. |
| “Live is off …” | You have switched the updates off, and this browser remembers that. Open **Lines** and switch **Live** on. |
| “… cannot be shown” | Press **Try again**. If that does not help, a stored setting can be the cause: the message has a button that deletes all settings of this page, also your watchlist. |
| “No access”, or a message about a token | Enter the `WEBAPI_AUTH_TOKEN` of the server in **Auth**, after each reload of the page. If the server has none yet, set one in `.env` and restart `mtdata-webapi`. |

More HTTP detail lives in [WEB_API.md](WEB_API.md). What the UI covers versus
omits is listed for contributors in [WEBUI_TOOL_COVERAGE.md](WEBUI_TOOL_COVERAGE.md).
