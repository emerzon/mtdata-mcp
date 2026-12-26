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

If a live quote has no bid or no ask, or its ask lies below its bid, it has no spread,
so spread-ranked scans leave the symbol out. A spread of zero is fine: on accounts
with raw spreads it is common, and the cheapest moment to trade.

Most brokers build bars from bid prices, so buying costs a spread more than the
chart shows. `data_fetch_candles` names the side in `price_basis` and the currency
in `price_currency`.

---

## Rank and scan a list

```bash
# Rank the current watchlist by spread, volume, and recent change
mtdata-cli symbols_top_markets --rank-by all --limit 5 --timeframe H1 --json

# Unusual moves: a calm pair that moves far more than usual comes before a coin that always moves a lot
mtdata-cli symbols_top_markets --rank-by move_vs_usual --json

# Exact global stock top-N; this can take many minutes on a large broker catalog
mtdata-cli symbols_top_markets --rank-by spread --universe all --category stocks --limit 5 --scan-budget-seconds 0 --json

# Scan visible majors: strong RSI and price above its average
mtdata-cli market_scan --group "Forex\\Majors" --rsi-above 60 --price-vs-sma above --sma-period 20 --timeframe H1 --json

# Symbols that opened today far above yesterday's close
mtdata-cli market_scan --preset gap-up --json

# Compact watchlist (max 20 names; unusable quotes stay visible)
mtdata-cli market_radar --symbols EURUSD,GBPUSD,XAUUSD --timeframe H1 --json
```

`market_radar` shows the symbols that you name, in your order. Without `--symbols`
it takes the well-known pairs that your broker has. `symbols_top_markets` ranks.
`market_scan` also **filters** (spread caps, RSI bands, and similar). Both rank by
the size of `price_change_pct` unless you choose another ranking. The rows show
these changes:

| Field | Meaning |
|-------|---------|
| `price_change_pct` | The last completed bar: its close compared with the close before. `bar_as_of` is when that bar opened |
| `usual_change_pct` | The average size of the 100 changes before that one. It tells you what is much for this symbol; `--rank-by move_vs_usual` ranks by the change in relation to it |
| `live_price_change_pct` | The running bar so far: the current bid compared with the last completed close. On `D1` that is the change of today, which `symbols_describe` calls `day_change_pct` |
| `gap_pct` | How far the current trading day (`gap_date`) opened from the close of the day before, whatever the timeframe. Only in scans for gaps |

After a break, the last completed bar can be old although nothing is missing: on a
Monday, the last daily bar of a stock is the one of Friday. Symbols whose bars have
different times are not strictly comparable. Then each row has its own `time`
instead of one `bar_as_of`, and `bar_rank_comparable` is false.

What is the same for all rows stands once above them, for example `asset_class` or
`quote_usable_for_live_trading`. What is normal, such as fresh bars and live quotes,
is not mentioned. `--detail full` has everything.

To rank by the running bar, use `--rank-by live_price_change_pct` for gainers or
`--rank-by abs_live_price_change_pct` for moves in both directions. Right after a
new bar has begun, these changes are small. Most brokers build bars from bid prices,
so a wide spread doesn't look like a rise; bars built from trades are compared with
the last trade.

Rankings by spread or live change need a quote. They leave out symbols whose market
is closed, or whose last quote is older than 5 minutes or lacks a bid or an ask;
`quote_eligibility` says how many and why. With `--quote-usable-only false`,
`market_scan` ranks old quotes, too, behind the current ones. A scan by completed
bars keeps such symbols anyway.
`quote_usable_for_live_trading` is stricter: it says whether an order could use the
quote. Symbols that accept only closing orders are left out unless you name them. If
your broker restricts a symbol, `allowed_direction` says what it allows.

The presets `gap-up` and `gap-down` find gaps of at least the distance that the
symbol usually moves in a day (`gap_vs_usual`). Use `--rank-by gap_pct` to see
smaller ones. No preset has a limit for `tick_volume`. The rows show it, so that you
can judge whether a symbol is too quiet, or set `--min-tick-volume`.

If a stock opens at a third of its last close, a fifth, or another usual part, that is
taken for a [stock split](LIMITATIONS.md#operational-limits), and its gap and its change
leave the jump out. The warning `possible_stock_split` names the symbol and the date. Look
it up, because a crash looks the same.

Both tools stop after 30 seconds. A result that was cut off is successful but
partial: check `ranking_complete` and `scan_status` before acting on it.
`market_scan` lists the symbols that it didn't reach in `unscanned_symbols`,
`market_radar` names them in a warning, and `symbols_top_markets` says where to go on
in `candidate_page`. Pass
`--scan-budget-seconds 0` to wait for all symbols. MetaTrader downloads the bars of
a symbol that you never opened only when somebody asks for them. If they don't
arrive during the scan, the symbol is in `failed_symbols`, or has `bar_stale: true`
and ranks last; try again after a few seconds.

The symbols are read one after another, so their quotes are not from the same
moment. `sampling_window` in the full result of `symbols_top_markets` says when the
scan began and ended. Temporary hidden-symbol activation is coordinated across local
MTData processes, so it does not leak into concurrent visible-universe listings.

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
mtdata-cli market_snapshot EURUSD --timeframe H1 --sections all --json
```

Still read-only. It does not place an order.

- `regime` is what [`regime_detect`](forecast/REGIMES.md) says without any settings: how
  large the moves are now compared with the bars before, and whether the price trends.
- `forecast` is the default [forecast](FORECAST.md) for the next 12 bars, or as many as
  you ask for with `--horizon`.
- If a part has a caveat, it is listed in `warnings`, and `scope` names the part.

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
  minute old. It knows nothing about your account and your own limits:
  `trade_session_context` looks at them, too.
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
whatever a calendar says. The exact hours of other symbols, such as gold, differ from
broker to broker. For them, `next_open` is the next hour of the week that had candles in
the last weeks, and there is no `next_close`. An order preview only says before when such
a market does not open.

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
evaluated, the scan fails regardless of this setting. A symbol that a filter stops,
or that has no usable quote for a ranking by quotes, is no failure. Statistical tools
such as `correlation_matrix` remain fail-closed unless you opt in.

---

## Deeper detail

- Order book (depth / DOM) is off unless you set
  `MTDATA_ENABLE_MARKET_DEPTH_FETCH=1` *and* your broker supplies it.
- `wait_event` can pause until the next candle close or a fill — see
  [WAIT_EVENT.md](WAIT_EVENT.md). Do not run long waits from the Web UI.
- Quote quality and scan limits: [CLI.md](CLI.md#explore-available-symbols).

`symbols_top_markets` also marks skipped metric evaluations as partial, exposes `evaluation_failures` by leaderboard, and never labels those rankings complete. It fails if none of the requested leaderboards can be evaluated.
