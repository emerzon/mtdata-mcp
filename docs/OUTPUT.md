# Response and output contract

**Audience:** Operator

**Plain English:** every tool answers with a small wrapper that says whether it
worked (`success`) plus the payload. This page is the contract for that wrapper
— useful when you write a script or an agent. Day-to-day CLI use only needs
`--json` and the [CLI guide](CLI.md).

CLI and [MCP](GLOSSARY.md#mcp-model-context-protocol) expose the canonical tool
payloads described here. Dedicated Web API chart routes may be more compact;
the Tools invoke path uses the same domain semantics. See
[WEB_API.md](WEB_API.md).

Presentation flags and exit codes: [CLI.md](CLI.md#output-contract).

---

## The response envelope

Successful tool responses are JSON objects that carry a `success` flag plus the tool's data:

```json
{
  "success": true,
  "symbol": "EURUSD",
  "timeframe": "H1",
  "data": [ ... ]
}
```

- `success` — `true` on success, `false` on failure. Always present on failures; most tools also set it on success.
- The remaining keys are tool-specific (`data`, `rows`, `levels`, `forecast`, etc.).
- List-style tools include a pagination block (see [Pagination](#pagination)).

> **Scripting tip:** branch on `success` first, then read the tool-specific fields. On the CLI, also check the [exit code](CLI.md#exit-codes). Over MCP, `isError` of the result is true whenever `success` is false, also for a blocked trade preview and for a `wait_event` that timed out.

JSON serialization is type-preserving: string values are never reparsed or
rewritten, and every finite float remains a JSON number with its value intact,
including tiny or large values represented with exponent notation. A number that
is missing or infinite is `null`. Whole numbers beyond 2^53, which JavaScript
rounds, get a second field with their digits as text, such as `ticket_exact`.
CLI, MCP and Web API convert answers in the same way.

### Partial composite results

Tools that combine independently requested symbols or sections use
`partial_failure: true` when at least one item succeeds and at least one fails.
Multi-symbol `market_status` also returns `requested_count`, `succeeded_count`,
`failed_count`, and machine-readable `failed_items`. Scans of `patterns_detect`
return `failed_items` with `timeframe`, `error`, and the `mode` if only one of
them failed. Radar, snapshot, and reports identify their missing rows or
sections in their domain-specific fields (`missing_symbols` on scan and radar).
Where `allow_partial` is exposed on explicit market lists, it keeps usable
results by default and is documented as permissive; set it to false when
automation requires `success: false` and a nonzero CLI exit for any omission.
Correlation and similar statistical tools stay fail-closed: a symbol without
usable bars fails the call unless you set it to true. Pairs that cannot be
compared, for example because one price did not move, are only left out. `warnings`
names what is missing, and `data_quality` counts it. If every requested item
fails, `success` is false regardless of `allow_partial`.

### Data provenance

Compact MT5-backed output identifies the provider once:

```json
{"source": {"provider": "mt5"}}
```

`detail=full` moves the complete source context under `meta.source`:

```json
{
  "meta": {
    "source": {
      "provider": "mt5",
      "broker_company": "Broker Co",
      "server": "Broker-Demo",
      "context_id": "2d86b49c6e6c8b9e",
      "context_available": true
    }
  }
}
```

The context id is a stable digest of the non-secret broker company/server pair,
so detached results can be compared without exposing an account login or
credentials. When account context is unavailable, `provider` remains `mt5` and
`context_available` is false. Method-level lineage such as candle price basis or
tick retrieval method remains in its tool-specific field.

Payloads computed without MT5 identify their actual producer instead. For
example, `market_status` for stock exchanges names `exchange_calendars`, the
Python package that knows their hours, holidays, and half days.
Pure timers omit `source` because they observe only elapsed time. A narrower
legacy label may remain in `data_lineage`; it never replaces the structured
source context.

---

## Detail levels (detail)

For tools whose schema includes it, `detail` controls **how much** a response
says. It is not a universal parameter.

| Value | Meaning |
|-------|---------|
| `compact` | **Default.** Results, safety gates, and non-nominal warnings only. Healthy telemetry and request echoes are omitted. |
| `standard` | More about the result, such as the levels of each zone in `confluence_levels`. |
| `summary` | Mostly totals in place of rows, as in `trade_history`. |
| `full` | Everything that the tool returned. Source, time, freshness, processing, quality, request, units, and diagnostics move to `meta`. |

The schema of a tool and the help of a command list only the levels that change
something there, and say in a sentence what each of them does. All tools accept
the other ones, too, and answer as with `compact`, so a script can ask several
tools for the same level.

Notes:
- `detail` changes verbosity **within** the sections a tool already returns; it does **not** add new analysis. For example, `market_snapshot` uses a separate `sections` parameter to choose analysis modules. Compact output exposes the selected structured results directly and reports only failed sections; full output retains the section-selection metadata. Exception: `data_fetch_candles --detail summary` replaces `data` rows with `summary_statistics` and `latest_candle`.
- Only `full` keeps the metadata. The other levels differ in the results that they show.
- Use `detail=full` when you need several metadata sections. For one field,
  prefer `output_fields` so the rest remains compact.

Compact catalogs and analyses also omit default filter echoes, static formula or
unit legends, repeated counts, and instructional prose when the structured
result already carries the same information. Compact rows of stored models have
the `model_id`, the horizon, how long the model is good for, and the `problem`
if it cannot be loaded. `detail=standard` adds what it learned from.
Empty task or trading collections return the collection without a second prose
explanation.

Repeated row constants may be lifted to the response root. `market_scan`,
`symbols_top_markets`, and `market_radar` do so with the kind of the symbols and the
state of their bars and quotes. A field is only lifted if it is equal in all rows, so
`quote_usable_for_live_trading: true` at the root means that every quote is usable.
Normal states, such as `bar_stale: false`, are left out.
Compact risk, confluence, outlier, and microstructure results likewise keep the
computed result and non-nominal quality state while omitting derivable windows,
healthy-status legends, and duplicate aggregate values. Use `detail=full` when
auditing those calculation and quality diagnostics.

### Anomaly-first warnings

Healthy compact output does not repeat `freshness`, `data_stale=false`, age,
threshold, reason, or policy fields. A non-nominal condition appears once:

```json
{
  "warnings": [
    {
      "code": "data_stale",
      "scope": "candles",
      "message": "The latest data is outside the expected freshness window.",
      "data_as_of": "2026-08-29T04:15:00Z",
      "age_seconds": 581
    }
  ]
}
```

Every warning has a `message`. It also has a `code` where a program may have to
react, for example `data_stale`, `history_too_short`, or `ranking_incomplete`,
and for orders `high_risk`, `wide_spread`, `reply_missing`, or
`guardrails_not_configured`. What went wrong with an order is not a warning, but
its [`error_code`](TRADING_SAFETY.md#what-became-of-a-live-order). The CLI passes on remarks
of Python libraries as `library_warning`. `scope` names the part of the answer
that is meant, and further keys give details.

If the terminal or a clock has a problem, every answer with prices, bars, or trades names
it: `mt5_broker_connection_error` (the terminal has lost its broker, so prices are old),
`mt5_clock_assumed` or `mt5_clock_error` (times may be some hours off), or `pc_clock_wrong`
(mtdata allows for that). See [TIMESTAMPS.md](TIMESTAMPS.md#how-mtdata-finds-the-clock).

A quote that is too old for live trading has the same code in every tool that
shows quotes: `data_delayed` after a minute, and `data_stale` after five
minutes. The short answer of `market_status` names it in `reason` instead.

Identical warning messages are emitted once, even when nested components
discovered the same condition under different scopes; the most specific code and
available context are retained. Warnings about different positions, symbols, or
timeframes stay separate. Candle rows do not repeat `bar_state` or
`gap_before`: a forming row is identified once by `forming_candle_index`.

Weekends, nights, holidays of stock exchanges, and daily pauses are no news. If
bars are missing at other times, one `missing_bars` warning says how many, and
where the longest gap is, also at the start of the period or of a page. It can
still be a holiday that mtdata does not know.
Holes of less than an hour count from four bars on, because MT5 makes no bar in
a minute without a quote. Full output lists every pause under
`meta.quality.session_gaps`, with `explained_by_trading_hours`.

---

## Richer output

Compact output is implicit. When the tool schema or command help lists
`detail`, set `detail=full` to retain the richer metadata and diagnostic
sections it produces. Tools without `detail` reject the parameter.

```bash
# Full market-session diagnostics
mtdata-cli market_status --detail full

# Full forecast context
mtdata-cli forecast_generate EURUSD --horizon 12 --detail full --json

# One full-detail field without the complete metadata envelope
mtdata-cli data_fetch_candles BTCUSD --output-fields symbol,source.server --json
```

## Field selection (output_fields)

`output_fields` narrows a response to specific top-level keys or dotted paths.
A selected field looks as it does in the answer without the selection; ask for
`detail=full` if you want the long form of a section. A field that only the full
answer has can be selected directly, too. Combine it with `--json` for
token-lean machine parsing:

```bash
mtdata-cli symbols_describe EURUSD --output-fields symbol,details.digits,details.point --json
mtdata-cli data_fetch_candles BTCUSD --indicators "rsi(14)" --output-fields symbol,indicator_engine.effective_backend --json
mtdata-cli data_fetch_candles BTCUSD --indicators "rsi(14)" --output-fields symbol,meta.processing.indicators.engine --json
```

A bare name selects a top-level key, or else the column of that name in the rows
of the answer: `close` returns `data.close` of candles. Use a dotted path such as
`general_news.title` for other nested values. Any requested path that is not
present is returned in `unresolved_output_fields`; projection never silently
searches unrelated nested objects for a matching key. A mixed projection keeps
the resolved values and sets `output_fields_status=partial`. If no requested
path resolves, the response sets `success=false`,
`error_code=output_fields_unresolved`, and `output_fields_status=failed`; the
CLI exits `1`. A tool that has changed something, such as a live `trade_place` or
`forecast_train`, then shows its whole answer with a warning instead, so that
`success` always says whether the order went through. A path with an empty name,
such as `a..b`, is refused before the tool runs, and blank selections count as
not given. The error envelope includes `request_id` and the tool name in
`operation`. `valid_output_fields` lists paths available to targeted selection,
including deep canonical `meta.*` paths and compact rows. Declared
row paths remain resolvable through an empty collection, so a flat account can
return `items=[]` for `trade_get_open --output-fields items.symbol` without
reporting `items.symbol` as unresolved. Strategy-attribution fields such as
`items.magic` and `items.comment` stay in compact `trade_get_open` rows so
`--output-fields` can select them without a detail override.

Field selection is authoritative across formats. JSON and TOON retain the same
selected keys; TOON may still apply the requested numeric precision. Compact
warnings and trading safety gates are carried automatically. Projecting
`bid,ask,spread` therefore cannot drop `usable_for_live_trading=false` or a
stale-quote warning, and a scan that ran out of time stays marked as `partial`.

`json` and `output_fields` are the shared output-shaping parameters available
across tools. A domain-specific parameter named `fields` (currently used by
Finviz fundamentals) selects source data and is not response projection.

---

## Pagination

An empty market-data window is a successful query, not a provider failure.
Both candle and tick tools return `success=true`, `data=[]`, `empty=true`, and
an `empty_reason` such as `market_closed_weekend`, `forming_bar_excluded`, or
`no_ticks_in_range`. Connection, symbol, validation, and provider failures keep
the normal error envelope and a nonzero CLI exit.

For a fully bounded tick range, the latest matching ticks are returned whether
`limit` is omitted or set to the same default of 20. Full output keeps the
sample's `last_quote`. Compact output
returns the tick rows and only adds a warning when freshness or quote quality
is non-nominal.
Bounded tick queries probe one event beyond the page. When `pagination.has_more`
is true, pass `pagination.next_cursor` back as `--cursor` with the same symbol,
start, and end values. The opaque cursor uses a raw-event offset, so ticks that
share a millisecond are neither skipped nor duplicated. In full output for
simplified rows, `pagination.returned` remains the number of rows actually
present while `source_events_returned` records the pre-simplification page
size.

Candles use the same continuation pattern. When `pagination.has_more` is true,
reuse `pagination.next_cursor` with the original symbol, timeframe, start, and
end values. The first warning then says which dates the page covers, and
`range_complete` is `false`. `total` is `null` unless mtdata has read the whole
period.

Every answer of a list that can be paged keeps one `pagination` block at its
root, at every detail level, including complete and empty pages. The five core
fields are always `offset`, `limit`, `returned`, `has_more`, and `total`. An
offset page adds `next_offset` only when more rows remain. A cursor page adds
`next_cursor` instead and may retain fields needed to continue safely, such as
`continuation_direction`, `selection`, `source_events_returned`, or
`total_lower_bound`. Full output may additionally include `more_available` and
provider diagnostics. An answer that is no page of a longer list, such as the
newest candles, has no such block.

`total` is an exact integer when the filtered collection is known before
slicing. This includes catalogs, symbols and options collections, forecast
tasks and models, denoise methods, market scan and radar rows, and unified news
pages. It is explicitly `null`, never silently omitted, when a bounded provider
or cursor probe cannot determine the complete collection size.

Public `limit` parameters cap the returned rows, including candles and ticks.
Historical samples used only for analysis are named `lookback` or `window_bars`,
so generic paging controls cannot silently shrink an analytical window.

```json
{
  "offset": 0,
  "limit": 50,
  "returned": 50,
  "has_more": true,
  "total": 420,
  "next_offset": 50
}
```

| Field | Meaning |
|-------|---------|
| `offset` | Zero-based start index of this page |
| `limit` | Page size requested (`null` when unbounded) |
| `returned` | Rows in this response |
| `has_more` | `true` when more rows remain after this page |
| `total` | Exact rows available before paging, or `null` when the provider cannot determine it |
| `next_offset` | Next offset for an offset page; present only when `has_more` is true |
| `next_cursor` | Opaque continuation for a cursor page; present only when `has_more` is true |
| `total_lower_bound` | Present only when `total` is unknown; minimum rows known to exist |
| `more_available` | Full-detail exact rows remaining, or `null` when unknown |

When a bounded provider can only prove that another row exists, `total` and
`more_available` remain `null`; `total_lower_bound` and `has_more` carry the
available evidence without presenting a page-size-dependent estimate as an
exact universe count.

An offset at or beyond a non-empty collection is a successful empty page, not a
transport error. It returns `success=true`, `empty=true`,
`empty_reason="page_beyond_total"`, `returned=0`, and `has_more=false`.
`pagination.page_beyond_total=true` distinguishes it from a genuinely empty
collection, while `pagination.suggested_offset` and the root `message`/`hint`
identify the last populated page and how to restart. News keeps the providers
queried before the page was sliced, so an out-of-range offset does not look like
a provider outage. A collection with `total=0` is simply empty and is not
marked beyond-total.

The `pagination` object is authoritative and is the only pagination
representation in canonical payloads. Root-level `total_count`, `offset`,
`limit`, `page`, `pages`, `has_more`, and `more_available` aliases are not
emitted. Generic compact collections omit a redundant root `count`; the row
array or TOON header already carries that size. Dedicated Web UI routes may
retain `count` in their route-specific DTO.
Tools that accept a one-based `page` input convert it to the zero-based
`pagination.offset` value. If a tool pages this way, as `calendar`, the results of
`screener`, and the provider pages of `news` do, ask for the next `page` instead of
`next_offset`.

`trade_get_open`, `trade_get_pending`, and `trade_history` continue with a cursor
only; `offset` counts the rows of earlier pages. For `trade_history` the default
page size is 20 (capped at 500), and `pagination.next_cursor` freezes the resolved UTC window plus the last
history time/ticket key. Reuse that cursor with unchanged history filters and
time controls. This avoids skips or duplicates when relative windows move or
the account history changes between calls. Trade-history cursors expire after
one hour; `offset` and `page` are not accepted by these tools. Cursors are opaque:
store and return the exact string rather than decoding it or depending on its
representation.

Compact trade-history responses retain `item_schema`. Deal rows keep the
monetary columns `profit`, `commission`, `swap`, `fee`, and `net_pnl` at stable
paths: a known zero is `0.0`, while unavailable source data is `null`.
`net_pnl` is the sum of the other four on that deal. The journal also counts the
costs of opening the position. `magic` is the number of the strategy that opened
the position, and `deal_magic` appears only if the deal itself has another one.

Page through results with `--offset` and `--limit`:

```bash
mtdata-cli tools_list --category forecast --limit 10 --offset 0 --json
mtdata-cli tools_list --category forecast --limit 10 --offset 10 --json
mtdata-cli market_radar --symbols EURUSD,GBPUSD,USDJPY --limit 2 --offset 2 --json
```

---

## Market-data timestamps

For candle and tick rows, `timestamp_format` is the authoritative description
of the serialized `time` value. The default is `iso_utc` (UTC `Z` strings).
`iso` renders ISO 8601 values in `CLIENT_TZ` (`iso_offset` in the payload).
`epoch` returns Unix seconds in UTC.

All times are ISO 8601, and times in UTC end in `Z`, not `+00:00`. Tables of bars
give them to the minute (`2026-08-28T04:15Z`). Most other times have seconds, and
those of quotes and ticks also fractions of a second (`2026-08-28T04:15:07.250Z`).

One answer can hold both forms, so parse times before you compare them. Python,
pandas, and JavaScript read all of them. A reader that insists on RFC 3339, such as
Go's `time.RFC3339`, refuses times without seconds; for candles, ask for
`timestamp_format=epoch` there.

Generic compact output relies on the serialized row value (`Z`, an explicit
offset, or numeric epoch) and omits repeated root timestamp metadata. The
dedicated `/api/history` DTO retains `timestamp_format` because the chart client
uses it to decode rows. Use `detail=full` for `meta.time`, including the data
anchor, retrieval time, window, timezone, and raw timestamp mode.

---

## Percentage units

Fields whose names end in `_pct` are scaled percent values: `1.0` means `1%`.
Their unit is reported as `percent`, not `percentage_points`. The latter term is
reserved for an actual difference between two percentages, such as a change in
win rate from 52% to 55% (`3 percentage points`). Decimal-return fields without
the `_pct` suffix use fractions, where `0.01` means `1%`.

One tool can answer in several units, so it names them once: in
`forecast_barrier_optimize`, `distance_unit` (`pct`, `pips` or `ticks`) is the unit of
`tp`, `sl`, `ev` and all costs. With `pct`, an `ev` of `-0.01` is a loss of 0.01%, not of 1%.

---

## Error envelope

Failures return a **structured** payload (not just a string) so callers can react programmatically:

```json
{
  "success": false,
  "error": "Symbol NOTAREALPAIR not found.",
  "error_code": "symbol_not_found",
  "request_id": "b0f3…",
  "operation": "symbols_describe",
  "remediation": "Use symbols_list to browse available broker symbols.",
  "related_tools": ["symbols_list"],
  "valid_values": { ... },
  "example": "mtdata-cli symbols_describe EURUSD",
  "documentation": "https://github.com/emerzon/mt-data-mcp/blob/main/docs/forecast/PATTERN_SEARCH.md",
  "details": { ... }
}
```

| Field | Always present | Meaning |
|-------|:---:|---------|
| `success` | ✅ | Always `false` on errors |
| `error` | ✅ | Human-readable message |
| `error_code` | ✅ | Stable lowercase machine-readable code (e.g. `symbol_not_found`, `invalid_date_range`, `invalid_input` for a wrong or missing argument). It is the same on the command line, over MCP, and over the Web API. Shared failures are unprefixed; the tool name lives in `operation`. |
| `request_id` | ✅ | Correlation id for logs |
| `operation` | | The tool that failed |
| `remediation` | | Suggested fix |
| `related_tools` | | Tools that can help |
| `valid_values` | | Accepted values when the failure was a bad argument |
| `example` | | A corrected example invocation |
| `documentation` | | Relevant doc pointer |
| `details` | | Structured, tool-specific context |

Prefer `error_code` over string-matching `error` when you need to branch on failure type. On the CLI, all wrong requests share [exit code `2`](CLI.md#exit-codes) and all other failures `1`; the Web API answers the same wrong requests with [status 422](WEB_API.md). Parse `error_code` to distinguish them.

To skip empty periods, look for `no_data`: tools that need bars answer so if the broker has none in the period. Do
not skip the period after `stale_data`: MetaTrader has quotes of that time, but its bars are not there yet, so try
again in a few seconds. The tools that list candles, ticks or trades return an empty list for an empty period,
`report_generate` says that its sections failed, and `trade_idea_compose` tells in `decision` why it has no plan.

A period that has not begun is `future_date_range` everywhere, one that ends before it starts `invalid_date_range`,
and a date that nobody can read `invalid_datetime`.

For `symbol_not_found`, market-data tools consistently include
`details.did_you_mean`, an ordered array of broker catalog candidates with
`symbol` and optional `description`/`group` fields. The field is present as an
empty array when no candidate matches, so callers do not need to parse names
from the human-readable error string.

If a stock has no quote that is good enough to trade, but your broker also offers
it with extended hours and quotes that version right now, `market_ticker` names it
in `related_live_symbols` (inside `details` if the call fails). Each entry has the
exact broker `symbol`, its `session_type`, and the recommended `quote_tool`, so
programs can go on without reading texts.

---

## Freshness and execution readiness

`usable_for_live_trading` is reserved for execution-oriented quote and session
outputs. Compact output keeps that single gate and emits a structured warning
only when freshness, market state, spread validity, or source agreement is
non-nominal. `detail=full` places the basis and measured ages under
`meta.freshness`:

- `quote_age_market_session_and_two_sided_quote` is the executable-quote
  check used by ticker, symbol status, symbol description, snapshots, and
  trading previews. The quote may be up to 60 seconds old, because a price that
  did not change is still the current price, and it needs a bid and an ask that is
  not below it. A spread of zero is valid. `freshness_state` says more: `live` up to 10 seconds, `recent` up to
  60, then `delayed` and `stale`. `quote_age_and_market_session` is the
  lower-level freshness result before quote quality is applied; do not treat it
  as sufficient execution evidence.
- Historical bars, forecasts, volatility estimates, and research backtests do
  not publish this execution-sounding boolean. Use `history_policy_ok`,
  `direction_actionable`, and `usage` for their respective contracts, then
  obtain a current quote before execution.
- Forecast optimizers that explicitly gate candidate viability may require both
  model-history and reference-quote readiness. Probability forecasts remain
  research outputs: they expose `execution_blockers` when an input fails but do
  not publish the execution-sounding readiness boolean.

`patterns_detect`, `support_resistance_levels` and `confluence_levels` use closed
bars only. With `detail=full`, they say so in `input_bar_policy: closed_bars_only`,
`latest_bar_complete: true`, and `forming_candle_status: excluded`; the short
answers of the first two have `input_bar_policy`, too. Level tools
may still use a live quote as their distance reference; check
`current_price_source` or `reference_price_source` separately from the
closed-bar structure policy. A closed bar no longer changes, but new ones add
to the result: a level gets another touch, or price closes through it. A high
or low counts as a touch only after price has moved away from it, so later bars
do not move the touches that are listed.

For an unbounded latest-data request, historical and analytical tools evaluate
the completed-bar freshness policy. Healthy compact results omit that
telemetry. A stale or unverified result carries one warning with its anchor and
age. Full output retains the measured status, policy, basis, and threshold in
`meta.freshness`. The age starts at the latest analyzed bar's close, not its
open. After a night, a weekend or a holiday, the last bar from before the pause
counts as fresh until a newer one can have closed.

Full `meta.time` separates retrieval time from the data anchor and labels each
basis. Compact reports keep their primary `data_as_of` anchor; other compact
tools omit nominal time telemetry unless a dedicated route needs it.

---

## TOON vs JSON

The canonical payload above is what you get with `--json` on the CLI and with
`json=true` from an MCP tool. Without it, both write the same answer as compact
text in the style of **TOON**: one line per field, and a table for a list of
records. `MTDATA_OUTPUT_FORMAT=json` makes JSON the default of the CLI; an MCP
client asks for it in each call.

The text is a display of that payload, not a second data contract: it has the
same fields under the same names. Only this is different:

- **Numbers** have seven significant digits, but at least two decimals. Broker
  prices stay exact that way. Numbers below 0.000001 and from 10^15 on have an
  exponent. The CLI writes every digit with `--precision full`; JSON always has
  every digit.
- A `p_value` of `0.0` displays as `<1e-6`, because tests round it.
- **Fields without content** (nulls, blank strings, empty objects) are left out.
  Empty lists such as `items`, `data`, `rows`, and `tasks` stay visible
  (`items[0]:`). In a table, a missing value is `null` and an empty list `[]`.
- **Strings** are quoted as in JSON if they contain a comma, colon, pipe, quote,
  or line break, or if they look like a number, `true`, `false`, or `null`.
- **Nested values in a table** are written as `low=1.07; high=1.08`, lists as
  `a|b`, and braces show where a deeper level ends. A string that contains one
  of these separators is quoted there, too.
- **Key order** follows payload insertion order and is not a public
  stability guarantee.

JSON remains the authoritative machine-readable form.

---

## See Also

- [CLI.md](CLI.md#output-contract) — TOON/JSON, `--precision`, exit codes
- [ENV_VARS.md](ENV_VARS.md) — `MTDATA_OUTPUT_FORMAT` and related settings
- [WEB_API.md](WEB_API.md) — how the same payloads are served over REST
