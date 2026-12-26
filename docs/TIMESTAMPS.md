# Timestamps and timezones

**Audience:** Operator

**Plain English for everyone else:** put these two lines into `.env`, and all
times you see are UTC (they end in `Z`) and look the same tomorrow:

```ini
CLIENT_TZ=UTC
MT5_SERVER_TZ=America/New_York+7   # the clock of most forex brokers
```

The rest of this page explains where the times come from, what mtdata does with
them, and what to check if they look wrong.

**Related:** [Setup](SETUP.md) · [Env vars](ENV_VARS.md) · [Output contract](OUTPUT.md) · [Trading hours](MARKET.md)

---

## The broker's clock

MetaTrader stamps quotes, bars, deals, and orders with the clock of the broker's
server, not with UTC. Most forex brokers set this clock to New York time plus 7
hours. Their trading day then ends at 17:00 in New York, when the forex day ends.
Seen from UTC that is 2 hours ahead in winter and 3 hours in summer.

(The [MetaQuotes documentation](https://www.mql5.com/en/docs/python_metatrader5/mt5copyratesfrom_py)
speaks of UTC, and a few terminals do keep it.)

mtdata converts every time to UTC when it leaves the terminal, and the times in
your requests back again. Answers show UTC, so do not add an offset yourself. Times in
requests are UTC, too, if you write no zone, with one exception: the
[end of an order](TRADING_SAFETY.md#when-a-pending-order-ends).

| Your broker | `MT5_SERVER_TZ` |
|-------------|-----------------|
| Most forex brokers: a daily bar ends at 17:00 in New York | `America/New_York+7` |
| Changes its clock on the European dates | `Europe/Athens`, or another [IANA name](https://en.wikipedia.org/wiki/List_of_tz_database_time_zones) |
| No summer time | leave it empty and set `MT5_TIME_OFFSET_MINUTES`, for example `120` |

`Europe/Athens` looks right for most of the year with the first kind of broker,
too, but is an hour off for about four weeks in spring and autumn.

### How mtdata finds the clock

A setting always counts. Without one, mtdata looks at the stored bars: forex
weeks open on Sunday at 17:00 in New York, so the first bar of a week shows the
offset. It compares a week in winter, one in summer, and one between the American
and the European clock change. If two pairs fit the same clock (New York + 7,
Athens, London, or UTC), it is proven and used at once. The log of the MCP server
and of `--debug` names the line for `.env` that saves this search at each start.

The quotes are the cross-check, once a minute. No quote can come from the
future. So a quote that is hours ahead of UTC proves a broker clock, and one that
is ahead even of that shows that a setting or the PC clock is wrong. Then
mtdata refuses to read bars, ticks, and deals (`mt5_clock_error`) and says what to
correct. If the stored bars show which of the two is right, only the other one is
named. Current quotes and open positions stay readable, because a quote that has
just arrived shows the present, whatever the setting says. So you can always close
a position.

With `--detail full`, `data_fetch_candles`, `market_ticker`, and the lists of
positions, orders, and past trades say in `clock_basis` what counted:

| `clock_basis` | Meaning |
|---------------|---------|
| `quotes` | A quote shows the clock. |
| `last_forex_quote` | The market is closed, and the last forex quote came right before the close. |
| `bars` | Nothing is set, but the openings of the weeks in the stored bars show the clock. |
| `assumed` | Nothing shows it at present. The setting is used, or UTC without one, and a warning says so (`mt5_clock_assumed`). |

### If the PC clock is wrong

The age of a quote is the present time minus the time of the quote, and the
present time comes from your PC. A clock that is 45 seconds slow makes every
quote look like one from the future, a fast one makes it look old. mtdata
therefore corrects the PC clock with the quotes, which carry the broker's time to
the millisecond:

1. No quote comes from the future, so the present is at least the time of the
   newest one. Whenever mtdata needs the present time, it looks at the symbols that
   were quoted last. On a demo account, new processes were 0.03 seconds behind the
   broker, 0.4 at most, and never ahead.
2. One quote with a wrong time does not count: another quote, or what is known of
   the PC clock already, has to show the same time within a second. The times of
   custom symbols never count, because the program that makes such a symbol sets
   them.
3. If the newest quote is more than 10 seconds ahead of the PC clock, or all quotes
   look older than that while forex or crypto should be quoted, mtdata watches the
   quotes for up to three seconds. The first new quote shows the present time, and
   also that quotes still arrive.
4. Ages, unfinished bars, the end of deal and tick queries and the start of
   `wait_event` use the corrected time. If the error is larger than ten seconds,
   every answer says so in `warnings` (`pc_clock_wrong`), for example "The PC clock is
   45 s slow." Smaller errors are normal, because Windows sets the clock only every few
   hours.

A PC clock that is 1 to 10 seconds fast looks right at first, because the last quote
could be that old. mtdata corrects it as soon as it sees a quote arrive, for example
during a wait.

You can use the times of one answer in the next request, even if the PC clock has
not reached them yet: a `start`, `end`, or `as_of` may be up to 15 minutes ahead of
it.

If no quote arrives, nothing shows whether the clock or the feed is wrong. Then
the PC clock counts: a quote that is 10 seconds or more ahead of it sets
`timestamp_in_future=true` and is not usable for trading. An order still accepts
a quote that is up to 30 seconds ahead; its preview with `--detail full` then
shows `clock_reconciled=true` and `local_clock_lag_seconds`. A close goes out
whatever the time of the quote is. An older tick never replaces the newest
quote. An error of more than 15 minutes is treated as a wrong timezone setting.

To repair the clock for good, open Windows **Settings → Time & language → Date &
time**, turn on **Set time automatically** and press **Sync now**.

### Clock changes

Broker time has one hour twice when clocks go back and skips one when they go
forward. Crypto trades in these hours, which lie on a Sunday.

- **Bars**: if both passes of the repeated hour are there, their order tells
  them apart. Otherwise the hour is read as standard time. Some brokers change
  their clock a few minutes late and so use an hour that does not exist; those
  bars are moved to their real time. If two bars then share a time, the later
  one stays and a warning names the number.
- **Deals, orders, positions and ticks** carry nothing that tells the two passes
  apart. They are read as standard time and marked with `time_ambiguous: true`:
  the shown time may be one hour too late. Nothing else in the row is affected,
  and such a position can be closed like any other.

---

## Settings

| Variable | Default | Purpose |
|----------|---------|---------|
| `MT5_SERVER_TZ` | found in the bars | The clock of the broker's server, summer time included. Also decides where trading days, weeks, and H4 bars begin. |
| `MT5_TIME_OFFSET_MINUTES` | `0` | A fixed offset from UTC. A non-zero value overrides `MT5_SERVER_TZ`. |
| `CLIENT_TZ` / `MT5_CLIENT_TZ` | not set | Your own timezone; `CLIENT_TZ` wins if both are set. See below. |
| `MTDATA_BROKER_TIME_CHECK` | `false` | Checks quotes and bars once more and reports the result in the diagnostics. |

With `CLIENT_TZ`, `temporal_analyze` counts the hours of your day. The periods of
`pivot_compute_points` and `confluence_levels`, and the time of the quote in
`symbols_describe` and `market_ticker --detail full`, are then local, with their offset,
such as `-06:00`. The [end of an order](TRADING_SAFETY.md#when-a-pending-order-ends) without a
zone counts on this clock, too. Without `CLIENT_TZ`, all of them are UTC. Only
`--timestamp-format iso`, which asks for local times, and ends of orders on the command line
then take the timezone of the PC.

An unknown timezone name stops the start with an error. A running server does not
notice a new time zone in `.env`; restart it.

Intraday bars follow the broker's clock, too: an H4 bar starts at 00:00, 04:00,
and so on in broker time, which can be 22:00 or 21:00 UTC. A week starts on
Sunday at 00:00 broker time.

---

## Time metadata

Compact candle responses retain a thin public time contract. `time_basis=utc`
describes normalized instant provenance, while `timestamp_format`,
`timestamp_mode`, `public_timestamp_mode`, and `timestamp_timezone` describe
the serialized row values. Candle and tick rows default to `timestamp_format=iso_utc`
(UTC `Z` strings) so output does not follow ambient `CLIENT_TZ`. Pass
`timestamp_format=iso` for client-local offset strings. UTC strings use
`iso_utc` / `utc`; client-local strings with an explicit offset use
`iso_offset` / `client_timezone`; numeric values use `epoch_seconds` / `utc`.
Latest-N queries expose `limit_satisfied`. Requests with dates expose
`range_complete`, and `query_applied` with the resolved start and end. Use
`pagination.next_cursor` to continue a period that is not complete. All its
pages show what was known at the first request, however long you take to read
them. If MT5 has no candles from the first part of the period or before it, the
reason is `history_starts_later`, and a warning names the first candle that
exists. If the whole period lies before that candle, the answer is empty and
`note` names it. A request with only an end asks for the candles before it, so
it is complete.

A timestamp start keeps bars whose open is at or after start. Timestamp ends use
`end_filter=bar_close` and keep bars whose close is at or before end — fully
contained bars only. Request full detail to inspect the full normalization
contract:

```bash
mtdata-cli data_fetch_candles EURUSD --timeframe H1 --limit 5 --detail full --json
```

A terminal that keeps broker time, the usual case, reports
`raw_time_basis=mt5_server_clock_epoch`, `raw_timestamp_mode=server_clock`, and
`time_normalization=server_clock_to_utc`. One that keeps UTC reports
`mt5_utc_epoch`, `native_utc`, and `mt5_utc_native`. These fields describe the
terminal, not the answer: its times are UTC in both cases. Public ISO values use
the configured display timezone and always include `Z` or an explicit numeric
offset; epoch values are UTC Unix seconds. Full detail keeps the source clock as
`raw_timestamp_mode`.
`forecast_generate` and `forecast_conformal_intervals` normalize all displayed
datetimes, including nested diagnostics and training windows, to UTC.
Trade-history payloads expose the same `raw_time_basis`, `time_basis`,
`raw_timestamp_mode`, and `time_normalization` fields, including when no symbol
filter was supplied. All trading tools show UTC times, whatever `CLIENT_TZ` is, so
a trade has the same time in `trade_get_open` and `trade_history`, and a date
filter such as `--start 2026-12-20 --end 2026-12-20` returns rows of that date.

When a broker changes its clock, one hour of broker time occurs twice in autumn
and one does not exist in spring. See [Clock changes](#clock-changes).

MT5 stamps candles at bar open. Daily, weekly, and monthly candle rows also
include `broker_session_date`. It uses the broker's timezone and tells apart
sessions whose UTC open falls on the preceding calendar date.

Requests that end now, whether or not they name an end, exclude the forming
candle by default. `--include-incomplete true` adds it. For an end in the past
there is no such candle: its values at that moment cannot be recovered.

With `--detail full`, `meta.quality` lists every pause between two candles in
`session_gaps`, also the one before a forming candle that was left out. Its
`bar_spacing` tells whether most candles are as far apart as the timeframe says.
That needs at least six candles, because two can have a weekend between them.
Most stocks have one H8 or H12 candle a day, and that counts as right.

If you ask for the newest bars, mtdata compares the last complete one with the
one that should be there by now:

- The trading hours explain the difference, for example after a weekend: the
  bars are fine. [MARKET.md](MARKET.md) lists the hours that mtdata knows.
- They do not, but no quote is newer than the bars: MT5 builds bars from
  quotes, so none is missing. You get the bars with `data_stale`, their age,
  and the reason. This happens on holidays and in pauses that mtdata does not
  know.
- A quote is newer than the last bar, or the terminal has lost its broker: bars
  are missing. mtdata waits up to a second for MT5 to load them. If a complete bar
  is still missing then, you get the error `data_fetch_candles_stale_data`. Below
  M30, up to three may be missing, because the price of a quiet symbol can stand
  still for minutes. Try again in a few seconds, or pass `--allow-stale true` to
  get the bars that are there.

All analyses wait in the same way, also for a period that ended some time ago. If the bars
do not arrive, the analysis goes on with those that are there, and a warning says up to when
MT5 has quotes and when its latest bar opened. Without a single bar in the period, you get the
error `stale_data`: try again in a few seconds.

For completed-bar analytics, `data_as_of` is the latest completed-bar close.
MT5 row timestamps stay bar-open and are exposed as `last_bar_open` (forecast
and barrier payloads) or the candle `time` column. Freshness ages are measured
from that close; forecast and volatility payloads identify this as
`latest_completed_bar_close_age_seconds`. Point-in-time `as_of` cutoffs must
not be in the future; an unfulfillable future cutoff is rejected instead of
falling back to current data.

---

## External providers

External sources do not use MT5 server time and are normalized separately:

- Finviz publish times and calendars use their provider/US-market context.
- The time filters of `news` are in UTC, whatever `CLIENT_TZ` is; results carry publication times.
- Options: expirations are days in New York, and all times of quotes and trades are UTC.

Compare sources using UTC absolute instants, and retain the `timezone` or source
metadata alongside saved results.

---

## If times look wrong

1. Look at the end of a time: `Z` means UTC. An offset such as `+02:00` means
   that you asked for local times, with `CLIENT_TZ` or `--timestamp-format iso`.
2. Read the `warnings`. They name a missing broker clock, a wrong PC clock, and a
   terminal without a connection to the broker.
3. Run the same request with `--detail full` and look at `clock_basis` and
   `timezone_note`.
4. Compare with the chart in MetaTrader. It shows broker time: with
   `America/New_York+7`, 22:00 UTC in winter is 00:00 there.

More: [TROUBLESHOOTING.md](TROUBLESHOOTING.md#timestamps-look-wrong).

---

## See also

- [ENV_VARS.md § Timezone](ENV_VARS.md#timezone)
- [OUTPUT.md](OUTPUT.md)
- [TROUBLESHOOTING.md](TROUBLESHOOTING.md)

Forecast `last_observation_epoch` and `last_observation_time` both identify the input bar's close. Full output exposes its earlier open separately as `last_bar_open_epoch` and `last_bar_open`. Consumers using the former observation epoch as an open-time key must switch to the explicit bar-open field.

Analytical history (forecasts, volatility, and regimes) resolves date-only
cutoffs to the end of that day before fetching and includes only bars completed
by that instant. For D1/W1/MN1 the day uses the configured broker calendar.
This differs from raw candle browsing, where a calendar label can select the
weekly or monthly period containing that date. A historical analysis never
uses the eventual close of an unfinished week or month.

Diagnostic `analysis_window.period_end` is the close of the last completed
input bar and matches `data_as_of`. The source row's earlier MT5 open timestamp
is retained separately as `last_bar_open`, and in scans as `bar_as_of`. When a forming bar
is explicitly included, `period_end_basis=forming_bar_snapshot` identifies the snapshot
bound. `period_end` of the [correlation and cointegration tools](CAUSAL_DISCOVERY.md) is
the same close, or the present time with `--include-incomplete true`.

W1/MN1 forecast timestamps preserve the observed broker period anchor, even
when it falls on a weekend. These keys identify calendar bars, not the first
tradable tick of the week or month. D1 and intraday projections retain their
session/weekend handling.


### Paging tick history

If you ask for a period with a start and an end, `pagination.next_cursor` leads to
the next page. The newest ticks come first, and the cursor leads back in time
(`continuation_direction=reverse`); within a page, the rows are in the order of time.
With `--selection first_n`, the pages go forward. The cursor marks the last tick that
you got, so ticks that arrive meanwhile change nothing. A cursor from an older version
of mtdata is refused: start again without one.

The newest ticks of a period are only looked for in the 30 days before its end. With a
start alone, or with `--selection first_n`, there is no such limit. How far back ticks go
at all is up to your broker. If MetaTrader finds none, the answer is empty and its `note`
says so. It stops looking after about eight seconds, because the terminal answers no
other program meanwhile.


### Pending-order expiration

`trade_place` shows the UTC instant in `expiration`, `trade_modify` in
`new_expiration`. `expiration_broker_time` is its configured broker-local
equivalent; after a live `trade_place`, only `--detail full` has it. The adapter
converts the UTC epoch to the terminal's detected clock only at submission. Check
the configured broker zone before using a pending order that expires across a
clock change.
