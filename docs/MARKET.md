# Find a market and read a quote

**Audience:** User

Before you forecast or think about a trade, answer four plain questions:

1. Does my broker list this symbol?
2. Is the market open (or is this quote stale)?
3. What is the current buy/sell price?
4. Which names on my list look active or cheap to trade right now?

**Dense terms:** [Bid / ask / spread](GLOSSARY.md#bidask-and-spread) · [Pip](GLOSSARY.md#pip) · [OHLCV](GLOSSARY.md#ohlcv) · [Support and resistance](GLOSSARY.md#support-and-resistance)

**Related:** [CLI](CLI.md) · [Web UI](WEBUI.md) · [Levels](LEVELS.md) · [Temporal sessions](TEMPORAL.md) · [Trading safety](TRADING_SAFETY.md)

---

## Quick start (read-only)

```bash
# What can MetaTrader 5 see?
mtdata-cli symbols_list --limit 10

# Details for one name (pip size, contract, live quote fields)
mtdata-cli symbols_describe EURUSD --json

# Latest bid / ask / spread
mtdata-cli market_ticker EURUSD --json

# Is a major stock exchange open, or can this FX symbol take new orders?
mtdata-cli market_status --region all --json
mtdata-cli market_status --symbol EURUSD --json
```

In the Web UI, picking a symbol and turning **Live** on is the ticker. **Watch**
opens a persisted watchlist (`market_radar`) so you can scan a few names without
retyping them. **Tools** can run any command in this page.

---

## Completed bars vs the live quote

A **completed bar** is a finished candle (yesterday’s close, last hour’s close).
A **live quote** is the current bid and ask.

Ranking tools keep those apart on purpose:

- Use bar fields (`close`, RSI, SMA) for “how did this market behave?”
- Use `bid`, `ask`, `mid`, and `quote_as_of` for “what would I pay *now*?”

If a live quote has no bid or no ask, or its ask lies below its bid, spread-ranked
scans drop it unless you pass `--quote-usable-only false` to inspect it on purpose.
A spread of zero is fine: on accounts with raw spreads it is common, and the
cheapest moment to trade.

Most brokers build bars from bid prices, so buying costs a spread more than the
chart shows. `data_fetch_candles` names the side in `price_basis` and the currency
in `price_currency`.

---

## Rank and scan a list

```bash
# Rank the current watchlist by spread, volume, and recent change
mtdata-cli symbols_top_markets --rank-by all --limit 5 --timeframe H1 --json

# Exact global stock top-N; this can take many minutes on a large broker catalog
mtdata-cli symbols_top_markets --rank-by spread --universe all --category stocks --limit 5 --scan-budget-seconds 0 --json

# Scan visible majors: strong RSI and price above its average
mtdata-cli market_scan --group "Forex\\Majors" --rsi-above 60 --price-vs-sma above --sma-period 20 --timeframe H1 --lookback 120 --json

# Compact watchlist (max 20 names; unusable quotes stay visible)
mtdata-cli market_radar --symbols EURUSD,GBPUSD,XAUUSD --timeframe H1 --json
```

`symbols_top_markets` ranks. `market_scan` **filters** (spread caps, RSI
bands, and similar). Price-change ranks compare the previous completed close
with the latest completed close over exactly one requested timeframe bar.
Each compact row includes that bar's `time` and `live_price_change_pct`: how far
the running bar has come since, from the last completed close to the current bid.
On `D1` that is the change of today. Most brokers build bars from bid prices, so a
wide spread doesn't look like a rise; bars built from trades are compared with the
last trade. To rank by the running bar, use `--rank-by live_price_change_pct` for
gainers or `--rank-by abs_live_price_change_pct` for moves in both directions. Right
after a new bar has begun, these changes are small. Those live modes
exclude quotes that are not usable for live trading by default. A mixed-session
result omits a single `data_as_of` and exposes `data_as_of_range` plus
`bar_time_alignment.comparable=false`.

Large `symbols_top_markets --universe all` requests use a 30-second sampling
budget by default. A budget-limited response is successful but explicitly
partial: check `ranking_complete`, `ranking_scope`, and `candidate_progress`
before acting on it. Pass `--scan-budget-seconds 0` for an exact global result
in one invocation. Every response includes a sequential `sampling_window`;
multi-symbol scans use `atomic=false` and `comparable=false` to disclose that
quotes were not captured at one instant. Completed-bar rankings separately
report whether their bar times align. Temporary hidden-symbol activation is
coordinated across local MTData processes, so it does not leak into concurrent
visible-universe listings.

For candidate partitions or a scan that stops at its time budget, continue with
`--candidate-offset` set to the returned `candidate_page.next_offset`. This
offset counts every attempted candidate, including evaluations that failed;
review `evaluation_failures` separately. Keep the universe and filters stable,
and merge each page's top-N rows by the ranking value until `has_more` is false.
`aggregation_required` identifies results that cover only part of the universe.

---

## One-shot pre-trade snapshot

`market_snapshot` packs a quote, nearby levels, and patterns so you do not
have to call five tools:

```bash
mtdata-cli market_snapshot EURUSD --timeframe H1 --json

# Also attach optional regime + forecast sections
mtdata-cli market_snapshot EURUSD --timeframe H1 --sections all --horizon 8 --json
```

Still read-only. It does not place an order.

---

## Session context (when you are closer to trading)

```bash
mtdata-cli trade_session_context EURUSD --json
```

This is the “what is my account and this symbol doing right now?” bundle:
session, quote, and open or pending exposure. It does not send orders.

Can you open a new position on a symbol right now? Ask `market_status`:

```bash
mtdata-cli market_status --symbol EURUSD
```

```text
symbol: EURUSD
status: probably_open
can_open_new_positions: true
allowed_direction: both
quote_as_of: "2026-12-08T13:20:18Z"
quote_age_seconds: 12
next_close: "2026-12-11T22:00:00Z"
```

- `can_open_new_positions` needs an open market and a quote that is at most a
  minute old.
- `allowed_direction` is what your broker allows for this symbol: `both`,
  `long`, `short`, `close_only`, or `none`.
- If you cannot open a position, `reason` says why: `weekend`, `holiday`, or
  `stale_age` for an old quote. `next_open` says when a closed market opens.
- `status` says *probably* open because MetaTrader does not tell whether a market
  is open. mtdata concludes it from the quotes and the hours below;
  `--detail full` shows how.

Give several symbols, separated by commas, to get one row for each. Without a
symbol, `market_status` lists the stock exchanges.

mtdata knows these trading hours, all in New York time unless the exchange has
its own:

| Symbol | Closed |
|--------|--------|
| Forex, metals, and everything unknown | Friday 17:00 to Sunday 17:00, 25 December, 1 January |
| Index CFDs | the same days, and every day from 17:00 to 18:00 |
| Stocks | outside the regular hours and on the holidays of their exchange |
| Crypto | never |

The hours, holidays, and half days of the exchanges come from the Python package
[exchange_calendars](https://github.com/gerrymanoim/exchange_calendars). To see
the closures of the next two weeks, run
`mtdata-cli market_status --detail full --json`.

A symbol counts as a stock only if the broker says so: in its path
(`Stocks\US`), its exchange field, or a suffix such as `.NAS` or `.DE`. If the
exchange of a stock is unknown, only the weekend counts as closed. And a quote
of the last minute always wins: while quotes arrive, the market is open,
whatever a calendar says. `next_open` and `next_close` are only given for forex pairs, index
CFDs, and stocks of a known exchange, because the exact hours of other symbols
differ from broker to broker.

`market_ticker`, `market_status`, and `market_snapshot` give the time of the quote
as `quote_as_of`, always in UTC. The ticker and the snapshot add
`usable_for_live_trading`. Use `--detail full` for everything that is known about
the age of a quote.

MetaTrader keeps a last quote for each symbol, and orders use that one. If it is
older than the newest quote that mtdata found, `market_status` says
`reason: submission_tick_not_fresh`. The full answer has the times of both, under
`tick`.

If some symbols of a list cannot be read, the answer has `partial_failure: true`
and names them in `failed_items`. Explicit symbol lists on `market_status`,
`market_scan`, and `market_radar` permit partial results by default
(`allow_partial=true`); radar also warns and lists `missing_symbols`. Pass `--allow-partial false` when a
pre-trade gate must fail if any requested name is omitted. `market_scan` also
tracks history and analysis failures in `failed_symbols`, sets
`ranking_complete=false`, and reports `partial_failure=true`. With
`allow_partial=false`, any such failure fails the scan. If no symbols can be
evaluated, the scan fails regardless of this setting; ordinary filter exclusions
remain successful no-match results. Statistical tools
such as `correlation_matrix` remain fail-closed unless you opt in.

---

## Deeper detail

- Order book (depth / DOM) is off unless you set
  `MTDATA_ENABLE_MARKET_DEPTH_FETCH=1` *and* your broker supplies it.
- `wait_event` can pause until the next candle close or a fill — see
  [WAIT_EVENT.md](WAIT_EVENT.md). Do not run long waits from the Web UI.
- Quote quality and scan limits: [CLI.md](CLI.md#explore-available-symbols).

`symbols_top_markets` also marks skipped metric evaluations as partial, exposes `evaluation_failures` by leaderboard, and never labels those rankings complete. It fails if none of the requested leaderboards can be evaluated.
