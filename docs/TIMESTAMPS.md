# Timestamps and timezones

**Audience:** Operator

**Plain English for everyone else:** set `CLIENT_TZ=UTC` in `.env` so saved
results look the same tomorrow. That is enough for the first week. The rest of
this page explains how MetaTrader 5 clocks are normalized when a broker does
not follow the usual UTC contract.

MetaTrader5 documents UTC request datetimes and UTC Unix epochs. Most terminals
follow that contract, but some broker terminals expose Unix-shaped values on
their server-clock axis. When a broker offset is configured, mtdata verifies
that variant from a fresh live tick and normalizes it at the MT5 boundary. See MetaQuotes' [`copy_rates_from`](https://www.mql5.com/en/docs/python_metatrader5/mt5copyratesfrom_py)
and [`copy_ticks_range`](https://www.mql5.com/en/docs/python_metatrader5/mt5copyticksrange_py)
documentation for the upstream UTC contract.

**Related:** [Setup](SETUP.md) · [Env vars](ENV_VARS.md) · [Output contract](OUTPUT.md)

---

## MT5 timestamp contract

The data path is:

```text
UTC request instant ──▶ MT5 adapter ──▶ terminal clock axis ──▶ UTC epoch
                                                                  │
                                                                  ▼
                                                        client display timezone
```

- Pass timezone-aware UTC datetimes to the MT5 Python API. mtdata converts
  parsed request times to that form.
- Native terminals pass UTC request bounds and returned epochs through.
- When a fresh tick is close to the configured broker offset rather than wall
  UTC, the adapter converts request bounds to the server-clock axis and
  returned `time`/`time_msc` values back to UTC exactly once.
- Epoch encoding is a terminal-wide contract. If the requested symbol is stale,
  the adapter probes a bounded set of visible symbols and reuses a confident
  live-symbol mode for closed symbols and unscoped account history.
- During a closed market, a configured positive broker offset is also applied
  when the raw tick is implausibly ahead of wall UTC but offset normalization
  places the last tick within the preceding four days. This keeps weekend
  snapshots deterministic without treating an ordinary Friday close as a
  future quote.
- Callers must not apply another broker offset to normalized payloads.
- `CLIENT_TZ` / `MT5_CLIENT_TZ` controls presentation. If neither is set,
  mtdata uses the local machine timezone when it can detect it, otherwise UTC.
  Explicit but invalid IANA timezone names are rejected at startup.

Full-detail timestamped payloads include timezone metadata (root `timezone`
and/or `meta.time`). Compact output omits nominal time telemetry; use
`--detail full` when a parser needs an explicit timezone field. Internal
filtering and range comparisons stay on the UTC epoch axis.

### If the PC clock is wrong

The age of a quote is the present time minus the time of the quote, and the
present time comes from your PC. A clock that is 45 seconds slow makes every
quote look like one from the future, a fast one makes it look old. mtdata
therefore checks the clock against the quotes, at most once a minute:

1. If the newest quote of all symbols in Market Watch fits the PC clock within
   10 seconds, nothing happens. A quote that is a few seconds ahead proves that
   the PC is at least that much slow; this is taken into account at once.
2. If it is more than 10 seconds ahead, or all quotes look older than that while
   forex or crypto should be quoted, mtdata watches the quotes for up to three
   seconds. The first new quote shows the present time exactly, and also that
   quotes still arrive.
3. From then on ages, unfinished bars, the end of deal and tick queries and the
   start of `wait_event` use the corrected time. If the error is larger than two
   seconds, answers that rate freshness say so in `timestamp_warning`, for
   example "The PC clock is 45 s slow. Turn on Windows time synchronisation."

If no quote arrives, nothing shows whether the clock or the feed is wrong. Then
the PC clock counts: a quote that is 10 seconds or more ahead of it sets
`timestamp_in_future=true` and is not usable for trading. An order or a close
still accepts a quote that is up to 30 seconds ahead; it reports
`clock_reconciled=true` and `local_clock_lag_seconds`. An older tick never
replaces the newest quote. An error of more than 15 minutes is treated as a
wrong timezone setting.

To repair the clock for good, open Windows **Settings → Time & language → Date &
time**, turn on **Set time automatically** and press **Sync now**.

---

## Broker session configuration

Broker wall-clock configuration is optional and is used only where a market
session, trading day, or calendar boundary needs broker context.

| Variable | Default | Purpose |
|----------|---------|---------|
| `MT5_SERVER_TZ` | — | The clock of the broker's server: `America/New_York+7` for most forex brokers, or an IANA timezone. Used to convert broker times to UTC, summer time included, and for trading days and sessions. |
| `MT5_TIME_OFFSET_MINUTES` | `0` | Fixed broker offset from UTC. A non-zero value overrides `MT5_SERVER_TZ`, including server-clock recognition and conversion. |
| `CLIENT_TZ` / `MT5_CLIENT_TZ` | auto-detect | Display timezone; `CLIENT_TZ` wins if both are set. |
| `MTDATA_BROKER_TIME_CHECK` | `false` | Optionally perform additional live tick/bar freshness verification. |

For deterministic stored output, pin the display timezone:

```ini
CLIENT_TZ=UTC
```

Add `MT5_SERVER_TZ` when broker-local session boundaries matter or when a
terminal exposes broker server-clock epochs. Without a broker offset, mtdata
uses the upstream native-UTC contract rather than guessing an offset from a
possibly stale tick:

```ini
MT5_SERVER_TZ=America/New_York+7
```

Intraday candle grids use this broker clock too. For example, an H4 grid at
00:00/04:00 broker time need not align to 00:00/04:00 UTC, and its UTC
boundaries can shift when the configured IANA zone enters or leaves daylight
saving time.

The adapter also checks fresh live ticks before caching that UTC assumption. If
a quote tracks the current minute and seconds but is in the future by an
approximately whole-hour broker offset, mtdata stops before querying history.
The error identifies the symbol and observed offset and asks you to load `.env`,
correct `MT5_SERVER_TZ` (or `MT5_TIME_OFFSET_MINUTES`), and restart the process.
This catches both a missing setting and a configured timezone whose current
offset disagrees with the live terminal clock.

---

## Time metadata

Compact candle responses retain a thin public time contract. `time_basis=utc`
describes normalized instant provenance, while `timestamp_format`,
`timestamp_mode`, `public_timestamp_mode`, and `timestamp_timezone` describe
the serialized row values. Candle and tick rows default to `timestamp_format=iso_utc`
(UTC `Z` strings) so output does not follow ambient `CLIENT_TZ`. Pass
`timestamp_format=iso` for client-local offset strings. UTC strings use
`iso_utc` / `utc`; client-local strings with an explicit offset use
`iso_offset` / `client_timezone`; numeric values use `epoch_seconds` / `utc`. Latest-N queries expose `limit_satisfied`; historical
ranges expose `range_complete`, `limit_reached`, and a `query_applied` block
that states whether the limit was anchored at the start or end. An omitted
range limit returns a 20-bar page and is reported as `default_limit`, not as a
user-requested count. Use `pagination.next_cursor` to continue the range.
Latest-N queries also default to 20 rows. A timestamp start keeps bars whose
open is at or after start. Timestamp ends use `end_filter=bar_close` and keep
bars whose close is at or before end — fully contained bars only.
Request full detail
to inspect the full normalization contract:

```bash
mtdata-cli data_fetch_candles EURUSD --timeframe H1 --limit 5 --detail full --json
```

With no configured broker offset, full payloads report
`raw_time_basis=mt5_utc_epoch`, `raw_timestamp_mode=native_utc`, and
`time_normalization=mt5_utc_native`. A detected server-clock terminal instead
reports `raw_time_basis=mt5_server_clock_epoch`,
`raw_timestamp_mode=server_clock`, and
`time_normalization=server_clock_to_utc`. Compact server-clock payloads retain
`time_normalization=server_clock_to_utc` without exposing the raw mode as the
public timestamp axis. Public ISO values use the configured display timezone
and always include `Z` or an explicit numeric offset; epoch values are UTC Unix
seconds. Full detail keeps the source clock as `raw_timestamp_mode`.
`forecast_generate` and `forecast_conformal_intervals` normalize all displayed
datetimes, including nested diagnostics and training windows, to UTC.
Trade-history payloads expose the same `raw_time_basis`, `time_basis`,
`raw_timestamp_mode`, and `time_normalization` fields, including when no symbol
filter was supplied.

When a broker changes its clock, one hour of broker time occurs twice in autumn
and one does not exist in spring. See [Clock changes](#clock-changes).

MT5 stamps candles at bar open. Daily, weekly, and monthly candle rows also
include `broker_session_date`; D1 rows include `broker_trading_day`. These
labels use the configured broker timezone and disambiguate sessions whose UTC
open falls on the preceding calendar date.

Latest-N requests exclude a forming candle by default. If that forming candle
starts after a broker session break, the response still retains the observed
discontinuity in `session_gaps` and `gap_after_last_bar`. In that case,
`bar_spacing.status=session_gaps_detected`; `spacing_matches_timeframe` may
remain true because it describes the dominant interval, while
`spacing_complete=false` describes the missing session interval.

If you ask for the newest bars, mtdata compares the last complete one with the
one that should be there by now:

- The trading hours explain the difference, for example after a weekend: the
  bars are fine. [MARKET.md](MARKET.md) lists the hours that mtdata knows.
- They do not, but no quote is newer than the bars: MT5 builds bars from
  quotes, so none is missing. You get the bars with `data_stale`, their age,
  and the reason. This happens on holidays and in pauses that mtdata does not
  know.
- Quotes are newer than the last bar by more than a few bars, or the terminal
  has lost its broker: bars are missing. mtdata waits up to a second for MT5 to
  load them and then refuses with `data_fetch_candles_stale_data`. Try again in
  a few seconds, or pass `--allow-stale true` to get the bars that are there.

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

## Troubleshooting

If candles appear shifted:

1. Inspect the payload's `timezone`; presentation may be client-local.
2. Set `CLIENT_TZ=UTC` and rerun the same absolute range.
3. Confirm the input included an explicit offset or `Z` when it was intended as
   an absolute instant.
4. Request `--detail full` and inspect `timestamp_mode`,
   `raw_time_basis`, and `time_normalization`.
5. Configure `MT5_SERVER_TZ` (preferred) or `MT5_TIME_OFFSET_MINUTES` to match
   the broker before relying on a terminal that exposes server-clock epochs.
6. Enable `MTDATA_BROKER_TIME_CHECK=1` for additional live freshness checks.

Do not manually shift public payload epochs. The configured broker offset is
applied inside the adapter only after server-clock mode is detected; applying it
again double-shifts the data.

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
is retained separately as `last_bar_open`. When a forming bar is explicitly
included, `period_end_basis=forming_bar_snapshot` identifies the snapshot bound.

W1/MN1 forecast timestamps preserve the observed broker period anchor, even
when it falls on a weekend. These keys identify calendar bars, not the first
tradable tick of the week or month. D1 and intraday projections retain their
session/weekend handling.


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


### Paging tick history

Tick ranges with an end default to `last_n`. Each page is chronological, and
the cursor moves toward older events (`continuation_direction=reverse`).
Pass `--selection first_n` with a start and end for forward backfills.
Full responses include clock details under `meta.time`; `pagination` stays at the root.


### Pending-order expiration

Placement and modification previews show the UTC instant in
`expiration_resolved_utc` and its configured broker-local equivalent in
`expiration_broker_time`. The adapter converts the UTC epoch to the terminal's
detected clock only at submission. Check the configured broker zone before
using a pending order that expires across a clock change.
