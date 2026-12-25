# CLI Guide

**Audience:** User

Type one command, get one result. That is the whole idea:

```bash
mtdata-cli <command> [options]
```

Try this first (read-only — it only *lists* markets):

```bash
mtdata-cli --help
mtdata-cli symbols_list --limit 5
mtdata-cli data_fetch_candles EURUSD --timeframe H1 --limit 20
```

Add `--json` when you want a structured result for a script or an assistant.
The default text layout is compact and human-readable ([TOON](GLOSSARY.md#toon)
— think “a small table with a header”). Stuck on an acronym (BOCPD, Kelly,
CVaR, …)? See the [glossary quick find](GLOSSARY.md#quick-find).

Prefer a website or a chat assistant? [WEBUI.md](WEBUI.md) · [MCP.md](MCP.md).

**Related:** [README](../README.md) · [Setup](SETUP.md) · [Glossary](GLOSSARY.md) · [Market discovery](MARKET.md) · [Output contract](OUTPUT.md) (Operator)

---

## Deeper detail: shell, batches, and long jobs

Each one-shot `mtdata-cli` start loads Python, runs one command family, and
exits. For a warmer loop, run `mtdata-cli shell` and type commands without the
`mtdata-cli` prefix until `exit` or `quit`.

The shell also accepts newline-delimited commands on stdin. Save such a file as
UTF-8, or as UTF-16 like PowerShell 5.1 does. Blank lines and `#` comments are
ignored. The process exits nonzero if any command fails.
For mixed failures, usage status `2` takes precedence over tool/provider status
`1`, regardless of command order.
Batch output is [NDJSON](GLOSSARY.md#ndjson): one JSON object per input line,
with `line`, `command`, `success`, and `status`. `result` holds parsed JSON, plain text,
or null for an empty response. Add `--json` after `shell` to get objects instead of
text. Diagnostics use `stderr`. Shared options may follow
`shell`, for example `mtdata-cli shell --json --timeframe H4`. The timeframe is the
default of every command that has one. A command that says otherwise how long to
wait or look, such as `wait_event --max-wait-seconds 30`, does without it.

A failed line does not stop the batch. So never put an order after a wait: if the
wait times out, the order still goes out. Two commands joined by `&&` stop at the
first failure (Bash, cmd, PowerShell 7):

```bash
mtdata-cli wait_event EURUSD --timeframe H1 && mtdata-cli trade_place EURUSD --volume 0.01 --order-type BUY --stop-loss 1.00 --take-profit 2.00 --dry-run true
```

The end of the candle is a success, even if you watch for an event with `--watch-for`
and it has not come. So if an order should follow the event only, limit the wait with
`--max-wait-seconds` instead ([more](WAIT_EVENT.md#example-2--wait-up-to-30-seconds-for-a-fill)).

`Ctrl+C` ends the whole batch. No later line runs, the last record says
`error_code: interrupted`, and the exit status is `1`. In the interactive shell it
only ends the current command.

Keep a long-lived process for agents and apps: `mtdata-stdio`,
`mtdata-streamable-http`, or `mtdata-webapi`.

One-shot `forecast_train` commands and stdin batches wait in the foreground so
their worker remains alive and the command returns the stored `model_id`.
Interactive shell, MCP, and Web API calls submit training in the background by
default. `forecast_generate --async-mode true` still requires one of those
persistent processes.

---

## Safety (trading commands)

`trade_*` can place, modify, or close **real** orders on the account logged into MT5.

- Prefer a **demo account** while learning.
- mtdata has no separate paper mode — demo terminal = simulated execution.
- Preview with `--dry-run true` before live sends.

| Safer research | Live execution |
|----------------|----------------|
| `symbols_*`, `market_*`, `data_fetch_*` | `trade_place` |
| `forecast_*`, `regime_detect`, `patterns_detect` | `trade_modify` |
| `report_generate`, `trade_risk_analyze`, `trade_get_*` | `trade_close` |

`trade_place`, `trade_modify`, and `trade_close` default to **preview mode** (`dry_run=true`). Set `--dry-run false` explicitly for a live request. Ticketless bulk closes require `--confirm-close-all true`; `--close-all` is needed only for an account-wide scope without a symbol or magic filter. Booleans on the CLI are `true` / `false`.

Full runbook: [TRADING_SAFETY.md](TRADING_SAFETY.md).

## Getting help

```bash
# List all commands
mtdata-cli --help

# Find a command in plain words, best match first
mtdata-cli help cancel order
mtdata-cli help barrier

# Help for one command
mtdata-cli forecast_generate --help
mtdata-cli regime_detect --help

# The same search for programs
mtdata-cli tools_list --search "cancel order" --json

# All tools, or those of one category
mtdata-cli tools_list
mtdata-cli tools_list --category forecast --json

# Machine-usable input schemas, constraints, defaults, and CLI forms
mtdata-cli tools_list --search portfolio_risk_decompose --detail full --json
```

`help`, `?`, `-h` and `--help` mean the same, also inside the shell. `help` with
words explains the eight commands that fit best and names the others.

Root-help headings use the same category identifiers accepted by `tools_list`:
`analysis`, `data`, `forecast`, `market`, `methods`, `news`, `options`,
`pattern_regime`, `report`, `research`, `symbols`, and `trading`. Each heading
prints its corresponding `tools_list --category ID` filter, so the visible
command group and machine-readable result stay identical.

A bare `tools_list` returns all callable tools, grouped by category. A search
returns the 10 that fit best, and `--detail full` 5 per page. Change that with
`--limit`, and use `--offset` for the next page.

In `--detail full`, each tool includes its versioned canonical `input_schema`
plus per-field `parameters` metadata with requiredness, defaults, descriptions,
constraints, and positional/option CLI forms. MCP and the Web API leave the CLI
forms out. The tool-level `cli` inventory comes from the
same completed argparse command parser used at runtime, so it also records
parser-only controls such as `--set`, companion mapping options such as
`--denoise-params`, aliases such as `--days`, hidden compatibility tokens, and
value transformations. Nested request objects remain linked through the schema's
`$defs` references.

Optional positional values also expose their canonical named form in command
help—for example, both `market_status EURUSD` and
`market_status --symbol EURUSD` are discoverable.

Help pages and the results of one-shot `tools_list`, `forecast_list_methods`, and
`forecast_list_library_models` are cached on disk after a successful
build. The key includes the command arguments, mtdata source state, relevant
environment settings (including client and broker timezone settings), and
installed forecast-library versions. A source, `.env`, timezone, or
dependency-version change causes an automatic rebuild. With `--detail full`, the
three lists say `catalog_source: rebuilt` or `cached`.

The cache keeps the newest 64 results for at most 14 days and 16 MiB, pruning
older entries automatically. It lives under
`%LOCALAPPDATA%\mtdata\catalogs-v1` on Windows and
`${XDG_CACHE_HOME:-~/.cache}/mtdata/catalogs-v1` elsewhere. Cleanup only removes
files positively identified as mtdata catalog entries. A single-library model
query only discovers that library.

---

## Output contract

JSON (`--json`) is the structured machine representation. It does not imply
`detail=full`: compact JSON and compact TOON share the same semantic fields.
CLI, MCP, and Web API share the success/error and output-shaping contract; see
[OUTPUT.md](OUTPUT.md). Scripts and agents that need JSON types instead of TOON
text must pass `--json`.

### TOON (Default)
Human-readable compact TOON output:
```bash
mtdata-cli symbols_list --limit 5
```

TOON includes a quick schema hint:
```
data[5]{symbol,group,description,currency_base,currency_profit,digits}:
  EURUSD,Forex\Majors,Euro vs US Dollar,EUR,USD,5
  ...
```
- `data[5]` is the number of rows returned
- `{symbol,...,digits}` lists the columns/keys in each row. TOON preserves the
  semantic fields in the payload selected by the requested detail level.

### JSON
Structured output for programmatic use:
```bash
mtdata-cli symbols_list --limit 5 --json
```

For scripts that always require JSON, set `MTDATA_OUTPUT_FORMAT=json` in the
environment or `.env` file. Accepted values are `json` and `toon`; an explicit
`--json` flag always selects JSON. A nonblank unsupported environment value is
a configuration error and exits with status 2 instead of changing formats.

JSON preserves string contents and finite numeric values, including tiny and
large values written with exponent notation. Text writes numbers with seven
significant digits, but at least two decimals, which keeps prices exact. Ask for
every digit when you need more:
```bash
mtdata-cli options_barrier_price --spot 100 --strike 100 --barrier 120 --maturity-days 30 --volatility 0.2 --precision full
```

There is no global `--decimals` option; tools with a domain-specific decimal
control document it in their own help. Precision controls only text
presentation; internal tool processing and JSON payloads keep numeric values.

### Detail and field selection
Compact output is implicit. `--detail` is a per-command domain parameter, not
a global CLI option. When a command's `--help` lists it, use `--detail full`
for richer runtime metadata, diagnostics, request context, and supporting rows:
```bash
mtdata-cli market_status --detail full
```

Commands whose help does not list `--detail` have one output shape and reject
the option. `--json`, `--output-fields`, and `--precision` are the global
presentation options.

Use `--output-fields` to project the response without changing domain
semantics. It can retrieve a targeted full-detail path without returning the
whole full payload. Compact warnings and trading safety gates remain attached:
```bash
mtdata-cli symbols_describe EURUSD --output-fields symbol,details.digits,details.point --json
mtdata-cli market_ticker EURUSD --output-fields bid,ask,spread --json
mtdata-cli data_fetch_candles BTCUSD --output-fields symbol,source.server --json
```

Bare field names address top-level keys or columns of the rows; dotted paths
address nested keys.
Misspelled or unavailable paths are reported in `unresolved_output_fields`.
When some requested paths resolve, the usable values are retained and
`output_fields_status=partial` makes the incomplete projection explicit. When
none resolve, the response has `success=false`,
`error_code=output_fields_unresolved`, and the CLI exits `1`. After a live order,
or another command that changes something, wrong names only add a warning: the
exit status tells whether the order went through. Use
`valid_output_fields` to choose available compact or targeted-rich paths.
This failure also includes the canonical `request_id` and `operation` metadata.
Use canonical paths such as `meta.processing.indicators.engine` when you want
the consolidated full-detail spelling. Compact `trade_get_open` rows keep
`magic` and `comment`, so strategy-attribution projection does not require
full detail.
Stable declared row paths remain valid when their collection is empty.

When `--output-fields` is set, JSON and TOON retain the same selected keys.
Without it, JSON and TOON both use the requested detail level. Use `--json`
when you need structured types, and `--detail full` when you need the complete
metadata envelope. TOON may also apply numeric display precision.

### Exit Codes

| Code | Meaning |
|------|---------|
| `0` | Command completed without a tool error |
| `1` | Something else than the command failed: the terminal, a data provider, too little data, a blocked trading preview, an unresolved output projection, a library that cannot be loaded (`tool_unavailable`), an interrupt, or no command selected |
| `2` | The command is wrong and would fail again: a missing or unknown option, a value, date, mapping, method or preset that does not exist or does not fit, options that contradict each other, an unsupported one-shot invocation, or a setting that cannot be read (`invalid_configuration`) |

A symbol, ticket, model or task that is not found gives `1`, because that depends
on your broker or on what is stored. So does every failure after an order was sent.

Calling `mtdata-cli` without a command intentionally remains exit `1`. Scripts
should parse the JSON `error_code` field when they need to
distinguish failures within an exit-code class.

Trading dry-runs with a top-level or nested `preview_ok=false` print the retained
preview body and exit `1`, or `2` if the request itself was wrong, such as
`trade_place` without a stop or `trade_close` without a scope. Most execution previews also return
`success=false`; `trade_idea_compose` keeps `success=true` when only the preview of its
order was refused. If it stands down before that, or plans both sides, it exits `0`:
read `order_ready`. Eligible previews
return `preview_ok=true` and exit `0`. Always inspect `blockers` before live use.

---

## Common Patterns

### Positional Arguments
Most commands take `symbol` as the first positional argument:
```bash
mtdata-cli forecast_generate EURUSD --horizon 12
mtdata-cli regime_detect EURUSD --method hmm
mtdata-cli data_fetch_candles EURUSD --limit 100
```

FX aliases such as `EUR/USD` and `eurusd` resolve to the broker name
(`EURUSD`). When the input differs from the resolved contract, the payload
echoes both `symbol` and `symbol_input`. Equity suffixes are load-bearing:
`TSLA.NAS` and `TSLA.NAS-24` are different contracts.

### Several values
Put several values into one option, separated by commas or blanks:
```bash
mtdata-cli data_fetch_candles EURUSD --indicators "rsi(14),ema(20)"
mtdata-cli forecast_backtest_run EURUSD --methods theta ses
```

Give each option once. An option that stands in a command twice is an error (exit
`2`), also under its other name, such as `--side` and `--order-type`. Only `--set`
can be repeated, for different settings.

### Timeframe
Specify market data granularity with `--timeframe`:
```bash
mtdata-cli data_fetch_candles EURUSD --timeframe M15 --limit 100
mtdata-cli forecast_generate EURUSD --timeframe H4 --horizon 24
```

Available timeframes: `M1`, `M2`, `M3`, `M4`, `M5`, `M6`, `M10`, `M12`, `M15`, `M20`, `M30`, `H1`, `H2`, `H3`, `H4`, `H6`, `H8`, `H12`, `D1`, `W1`, `MN1`. Broker history availability may vary.
`h1` and `1h` work as well as `H1`. Only `1M` is refused, because it can mean a minute (`M1`) or a month (`MN1`).

### Parameters
Pass method-specific parameters with `--params`:
```bash
mtdata-cli forecast_volatility_estimate EURUSD --method ewma --params "lambda_=0.94"
mtdata-cli regime_detect EURUSD --method rule_based --params "window_bars=300"
```

Format: `key=value key2=value2` (space-separated), `key=value,key2=value2`
(comma-separated), or JSON `{"key": value}` — all three are accepted. Compact
values use JSON-like scalar types: `true`/`false`, `null`, finite numbers, arrays,
and objects become native values. Quote a numeric-looking value, such as
`code="001"`, when it must remain a string.

Companion mappings such as `--denoise-params` and `--config-params` use the same
formats. A mapping that cannot be read is a usage error (exit `2`); it is never
silently replaced with defaults. So is an option without its value, except for
`--simplify`, and the path of a file: write the settings themselves.

`--set` gives a single setting of such an option, and can be repeated:
```bash
mtdata-cli forecast_generate EURUSD --method analog --set params.window_size=64 --set params.top_k=20
```

### Reduce Large Outputs (Simplify)
Use `--simplify` to downsample returned rows for charting or large exports.

```bash
# A whole period in 200 points
mtdata-cli data_fetch_candles EURUSD --start "2026-01-01" --end "2026-06-30" --simplify

# Choose an algorithm + target points
mtdata-cli data_fetch_candles EURUSD --timeframe M1 --limit 5000 --simplify lttb --simplify-params "points=500"

# Raw ticks can also be simplified
mtdata-cli data_fetch_ticks EURUSD --limit 20000 --simplify rdp --simplify-params "points=2000"
```

Full-detail tick rows preserve MT5 snapshot fields: `bid`, `ask`, `last`,
`volume`, `volume_real`, and `flags`. Compact rows omit unavailable last-trade
and zero-volume fields, but always include `spread_snapshot_valid`; the
response-level `last_unavailable` and, when volume columns are present,
`volume_fields` describe omissions. The volume fields
describe the current last trade, not a row-level tick count; use full-detail
`flags` to identify trade-change events. Candle rows continue to use
`tick_volume` for the broker's per-bar Bid-update count. Tick history uses all
`COPY_TICKS_ALL` records, so its `tick_count` can be larger when ask-only updates
occur. Use `bid_update_count` to compare the tape with candle `tick_volume`;
the response fields `tick_volume_event_basis` and `tick_count_event_basis`
make both definitions explicit.

See [SIMPLIFICATION.md](SIMPLIFICATION.md) for algorithms and parameters.

### Method Parameters
For forecast methods, use `--params`:
```bash
mtdata-cli forecast_generate EURUSD --method arima --params "p=2 d=1 q=2"
mtdata-cli forecast_generate EURUSD --method mc_gbm --params "mu=0.0001 sigma=0.001" --ci-alpha 0.05
```

Free-form `--params` and detector `--config` mappings are strict: an unknown
key fails before data fetching or model execution and reports the valid keys
for the selected method, with close-name suggestions when available. Put
command options at the top level. On `forecast_barrier_optimize`, grid
inclusion follows `--detail`: `full` lists every viable pair, `standard` the ten
best, and `compact` none unless you set `--top-k`. `--candidate-filter all` adds
those that are not viable.

---

## Date Inputs

Commands accepting `--start` and `--end` parse flexible date strings:
```bash
# A day, week, month, or year
mtdata-cli data_fetch_candles EURUSD --start yesterday --end yesterday
mtdata-cli data_fetch_candles EURUSD --start "last month" --end "last month"
mtdata-cli data_fetch_candles EURUSD --start 2025-12-01 --end 2025-12-31

# From a moment until now
mtdata-cli data_fetch_candles EURUSD --start "2 days ago"
```

**Whole periods.** A text that names a day, week, month, quarter, or year stands
for all of it. `2026-12-04`, `Dec 4`, `12/04/2026`, `04.12.2026`, `2026.12.04`,
`friday`, `yesterday`, `last week`, `November 2026`, `this month`, `Q3 2026`, and
`2026` all work. `--start` is the first moment of the period and `--end` the last one,
so `--start "Dec 3" --end "Dec 4"` contains both days. Weeks run from Monday to
Sunday. Slashes put the month first and dots the day.

Days begin at midnight UTC. For D1/W1/MN1 candles they begin at midnight of the
broker, which can still be the previous date in UTC.

**Exact moments.** A time (`2026-12-04 14:30`) and a distance (`2 days ago`)
mean that moment. Scripts should add a timezone, either an ISO offset
(`2026-08-03T09:30-04:00`) or an IANA name
(`2026-08-03 09:30 America/New_York`). A date with such a name but no time is
midnight there. Local times that daylight saving skips or repeats are rejected;
an ISO offset says which one you mean. Only candles
that had closed by an exact end are returned. With `--end now`,
`--include-incomplete true` adds the candle that is forming.

**The day of your broker.** `trade_history` and `trade_journal_analyze` also take
`--start "broker day"`: the last midnight on the clock of the broker, which is 22:00
or 21:00 UTC for most forex brokers.

**Periods that are not over.** Candles, ticks, `trade_history`, and
`trade_journal_analyze` of `this week` or of a date range that ends tomorrow are
read until now. Candle answers then have `end_clamped_to: now` and
`effective_end` in `query_applied`; the two trade commands show the present time
as `period_end`. Other commands accept today as the end, but no later date. A
start in the future is an error.

Candle responses name the resolved instants in `query_applied`, full ones also
the bound modes.
D1/W1/MN1 date-only bounds need the clock of the broker, from `MT5_SERVER_TZ`
(or a non-zero `MT5_TIME_OFFSET_MINUTES`) or from the stored bars; they do not
silently assume UTC.

Malformed bounds return `error_code=invalid_datetime`, retain a corrected
example or remediation, and exit `2`. Each supplied bound is parsed before
range-order and future-end checks, so an invalid `--start` is not masked by a
future `--end`.

For ticks, days always begin at midnight UTC: `--start 2026-08-14` begins at
`2026-08-14T00:00:00Z`, and `--end 2026-08-14` includes the day until midnight.
Pass an explicit timestamp when the window must match a broker session open.

**How many candles.** With `--start`, you get all candles of the period, up to
300. That is enough for yesterday in M5, last week in H1, or last year in D1. If
there are more, the answer starts with the dates that it covers. Repeat the
command with `--cursor` and the value of `pagination.next_cursor` to get the
next ones, or pass a larger `--limit`. `--selection last_n` starts at the end of
the period instead, and its cursor leads back in time. Every page keeps its rows
in ascending time order. Without `--start`, you get the latest 20 candles, or
the last 20 before `--end`.

---

## Command Categories

### Data
| Command | Description |
|---------|-------------|
| `symbols_list` | List available trading symbols |
| `symbols_describe` | Get symbol details (pip size, contract, etc.) |
| `symbols_top_markets` | Rank the top MT5 markets by spread, recent volume, or recent price change |
| `market_scan` | Filter MT5 symbols by spread, price change, volume, RSI, and SMA |
| `market_radar` | Compact watchlist scan (quote, spread, change, freshness; max 20 names) |
| `data_fetch_candles` | Fetch OHLCV candles with optional indicators |
| `data_fetch_ticks` | Fetch ticks: the newest, the first ones after `--start`, or those of a period ([paging](TIMESTAMPS.md#paging-tick-history)) |
| `market_depth_fetch` | Get order book (DOM) — requires `MTDATA_ENABLE_MARKET_DEPTH_FETCH=1` |
| `market_ticker` | Get current bid/ask/spread snapshot |
| `market_snapshot` | Unified pre-trade snapshot (quote, levels, patterns; optional regime/forecast sections) |
| `market_status` | Show the major-equity exchange calendar globally or by explicit venue, or MT5 tradability for a broker symbol |
| `wait_event` | **Blocking:** wait for a candle close or a timed event — see [WAIT_EVENT.md](WAIT_EVENT.md) |

### Forecasting
| Command | Description |
|---------|-------------|
| `forecast_generate` | Generate price forecasts |
| `forecast_list_methods` | List available forecasting methods |
| `forecast_list_library_models` | List models in a specific library |
| `forecast_backtest_run` | [Test forecast methods on past prices](forecast/BACKTESTING.md) |
| `strategy_backtest` | [Trade a simple rule on past prices](STRATEGY_TESTING.md) at real costs |
| `forecast_conformal_intervals` | Test the range of a forecast on past prices and correct its width |
| `forecast_volatility_estimate` | Forecast volatility |
| `forecast_tune_optuna` | [Look for better settings](forecast/TUNING.md) of a method, and check them on later prices |
| `forecast_optimize_hints` | The same search on several timeframes |
| `forecast_tune_genetic` | The same with a genetic search, which rarely finds better ones |

### Async Training & Model Store
| Command | Description |
|---------|-------------|
| `forecast_train` | [Train a model and store it](FORECAST.md#background-training--model-store) for settings that take long |
| `forecast_task_status` | Show how far a training is |
| `forecast_task_wait` | Wait for a training, and return its forecast if `forecast_generate` started it |
| `forecast_task_cancel` | Cancel a training |
| `forecast_task_cancel_all` | Preview or cancel all trainings that wait or run |
| `forecast_task_list` | List trainings of the last day |
| `forecast_models_list` | List stored models, and how long they are good for |
| `forecast_models_delete` | Preview or delete one stored model |
| `forecast_models_cleanup` | Preview or delete stored models that nobody has used for a while |

`forecast_generate` uses a stored model if the method, the symbol, the timeframe, the horizon and all
settings are the same, and if it is not too old. Stored models are in `~/.mtdata/models`, and the list
of trainings is in `~/.mtdata/forecast/jobs.sqlite`.
[ENV_VARS.md](ENV_VARS.md#async-training--model-store) shows how to change this.

### Risk Analysis
| Command | Description |
|---------|-------------|
| `forecast_barrier_prob` | [Odds and average result of one TP/SL pair](BARRIER_FUNCTIONS.md) |
| `forecast_barrier_backtest` | [Check TP/SL calibration on completed bars](BARRIER_FUNCTIONS.md#validate-probabilities-on-history) |
| `forecast_barrier_optimize` | Search for TP/SL levels and judge the best pair |
| `labels_triple_barrier` | [What came first after each past bar](forecast/UNCERTAINTY.md#what-came-after-each-past-bar): target, stop or neither |
| `regime_detect` | Is the market calm or volatile, since when, and does it trend? |

### Time-Series Diagnostics
| Command | Description |
|---------|-------------|
| `stationarity_test` | [Does the price return to a mean?](TIME_SERIES_DIAGNOSTICS.md#does-the-price-return-to-a-mean) ADF, KPSS and Phillips-Perron tests |
| `seasonality_detect` | [Find cycles](TIME_SERIES_DIAGNOSTICS.md#does-anything-repeat) in returns, volatility, range or volume |
| `outliers_detect` | [Bars that stand out](TIME_SERIES_DIAGNOSTICS.md#which-bars-stand-out) by their move, range or volume |
| `volatility_term_structure` | [Is the market livelier than usual?](TIME_SERIES_DIAGNOSTICS.md#is-the-market-livelier-than-usual) Usual move and volatility over the last bars |

### Indicators & Patterns
| Command | Description |
|---------|-------------|
| `indicators_list` | List available indicators |
| `indicators_describe` | Get indicator details |
| `patterns_detect` | Detect candlestick, chart, harmonic, fractal, and Elliott patterns |
| `volume_profile_levels` | Show at which prices most of the volume traded (POC, VAH, and VAL) |
| `confluence_levels` | Show where pivots, turning points, and Fibonacci levels lie close together |
| `pivot_compute_points` | Calculate pivot levels |
| `support_resistance_levels` | Show the nearest prices at which price turned before |
| `correlation_matrix` | Pairwise correlation matrix between symbols |
| `cross_correlation` | Estimate lead/lag correlation between two symbols |
| `cointegration_test` | Engle-Granger pair tests or Johansen multivariate cointegration |
| `causal_discover_signals` | Granger predictive-link discovery between symbols |

The root `--timeframe` default maps to `--pivot-timeframe` for
`confluence_levels`; an explicit command-level `--pivot-timeframe` takes
precedence. `--sr-timeframe` remains independent and defaults to `auto`.

Volume profile example:

```bash
mtdata-cli volume_profile_levels EURUSD --json
```

Without a window it covers the last 240 one-minute bars. Pass a start, or a
timeframe with a number of bars, for another period:

```bash
mtdata-cli volume_profile_levels EURUSD --timeframe H1 --lookback 168 --bucket-points 10 --json
```

Windows of up to one day and 50,000 ticks are built from ticks, longer ones are
estimated from one-minute bars. `profile_source` names which one it was.

For fractal + volume-structure confluence, opt in through pattern config:

```bash
mtdata-cli patterns_detect EURUSD --timeframe H1 --mode fractal --config '{"volume_profile":true,"volume_profile_tolerance_points":25}' --json
```

See [LEVELS.md](LEVELS.md) for the full pivots, support/resistance, confluence, and volume-profile reference.

### Denoising
| Command | Description |
|---------|-------------|
| `denoise_list_methods` | List denoise methods with their dependencies, causality support, and auto parameters |
| `denoise_describe` | Describe one denoise method and its supported options and defaults |

Denoising is applied to data via the `--denoise`/`--denoise-params` flags (see [Reduce Large Outputs](#reduce-large-outputs-simplify) and the examples below). Use `denoise_list_methods`/`denoise_describe` to discover method names and parameters first. See [DENOISING.md](DENOISING.md) for the full reference.

### Trading
| Command | Description |
|---------|-------------|
| `trade_account_info` | Get account info |
| `trade_session_context` | Quote, account, and your positions and orders in one symbol, and whether you could open something now |
| `trade_idea_compose` | [Plan a trade](TRADE_IDEAS.md): stop, target, volume, costs and odds. It never sends an order |
| `trade_place` | Place orders |
| `trade_close` | Close positions |
| `trade_modify` | Modify orders |
| `trade_get_open` | Get open positions |
| `trade_get_pending` | Get pending orders |
| `trade_history` | Get trading history |
| `trade_journal_analyze` | What your closed positions brought, and whether luck alone explains it |
| `trade_execution_quality` | [What your past fills cost](ADVANCED_ANALYTICS.md#execution-quality) in spread, slippage and fees |
| `trade_risk_analyze` | Analyze position risk |
| `trade_var_cvar_calculate` | Estimate portfolio VaR/CVaR from open positions |
| `trade_stress_test` | Apply deterministic percentage shocks to open positions |

See [TRADING_RISK.md](TRADING_RISK.md) for position sizing (fixed-fraction + Kelly), VaR/CVaR, and stress-test parameters and output.
See [History and journal](TRADING_SAFETY.md#history-and-journal) for what
`trade_history` and `trade_journal_analyze` count.

### News, calendar, and company context
| Command | Description |
|---------|-------------|
| `news` | Ranked headlines + event buckets. Pin `source` or use `view=ticker` / `view=market` for a raw provider page. See [NEWS.md](NEWS.md). |
| `calendar` | Filterable economic / earnings / dividend table (`--kind`, `--view period` for this-week earnings). |
| `equity_profile` | US-issuer dossier (`--sections` summary, description, ratings, peers, insider). |
| `screener` | Equity screen, or `--list-filters true` for the filter catalog. |
| `asset_performance` | Delayed forex/crypto/futures/insider context (`--universe`). Not a live broker quote. |

These four table/dossier commands currently use Finviz as the research adapter.
Exchange tickers such as `AAPL` are accepted; broker suffixes such as
`AAPL.NAS` are normalized and reported as `requested_symbol` / `finviz_ticker`.
Full examples: [FINVIZ.md](FINVIZ.md) (User). Everyday headlines: [NEWS.md](NEWS.md).

### Advanced MT5-native analytics

| Command | Description |
|---------|-------------|
| `market_microstructure_analyze` | Analyze tick liquidity and feed-appropriate order-flow proxies |
| `strategy_validate` | [Check whether trading rules beat chance](STRATEGY_TESTING.md) after real costs |
| `portfolio_risk_decompose` | Decompose filtered-historical VaR/CVaR and proposed-trade risk |
| `market_relative_strength` | [Rank symbols](ADVANCED_ANALYTICS.md#relative-strength) by how far they moved beyond the move they have in common, or beyond a benchmark |

See [ADVANCED_ANALYTICS.md](ADVANCED_ANALYTICS.md) for data requirements, examples, and caveats.

### Reports
| Command | Description |
|---------|-------------|
| `report_generate` | Generate a fast market-context and forecast report; use `--template basic` for broader analysis |

### Temporal Analysis
| Command | Description |
|---------|-------------|
| `temporal_analyze` | [Compare hours, sessions, weekdays or months](TEMPORAL.md): range, volume, spread and return |

### Options & QuantLib
| Command | Description |
|---------|-------------|
| `options_provider_status` | Say from which provider option chains come, according to the settings |
| `options_expirations` | List the dates on which options expire |
| `options_chain` | Show the option chain of a share, fund or index, with volatility and Greeks |
| `options_barrier_price` | Price a barrier option on your machine |
| `options_heston_calibrate` | Fit Heston's volatility model to the options of one expiration |

See [OPTIONS_QUANTLIB.md](OPTIONS_QUANTLIB.md) for detailed examples.

---

## Examples by Task

### Explore Available Symbols

Longer tour: [MARKET.md](MARKET.md). News tour: [NEWS.md](NEWS.md). Waits:
[WAIT_EVENT.md](WAIT_EVENT.md).
```bash
# List forex pairs
mtdata-cli symbols_list --limit 20

# Get details for a symbol
mtdata-cli symbols_describe EURUSD --json

# Rank the current watchlist by spread, volume, signed change, and absolute change
mtdata-cli symbols_top_markets --rank-by all --limit 5 --timeframe H1 --json

# Include hidden symbols within a bounded comparable category
mtdata-cli symbols_top_markets --rank-by spread --limit 10 --universe all --category forex --json

# Wait for one exact global stock leaderboard (large broker catalogs may take minutes)
mtdata-cli symbols_top_markets --rank-by spread --limit 10 --universe all --category stocks --scan-budget-seconds 0 --json

# Scan visible majors for strong RSI and price above SMA
mtdata-cli market_scan --group "Forex\\Majors" --rsi-above 60 --price-vs-sma above --sma-period 20 --timeframe H1 --json

# Scan an explicit symbol basket for oversold names with tight spreads
mtdata-cli market_scan EURUSD,GBPUSD,USDJPY --rsi-below 35 --max-spread-pct 0.03 --json

# Multi-symbol selectors use the canonical `symbols` selector.
```

`market_scan` and `symbols_top_markets` keep completed-bar values such as
`close` separate from the current executable quote. When a quote is available,
rows expose `bid`, `ask`, and `quote_as_of`; use those fields for a live
mark and the bar fields for ranking and indicator context. Price-change rows
also have `live_price_change_pct`, the change of the running bar: from the last
completed close to the current bid. Use
`--rank-by live_price_change_pct` for gainers or
`--rank-by abs_live_price_change_pct` for two-sided live movers. Spread-ranked
and live-ranked scans plus the `tight_spread` preset leave out symbols whose
market is closed, or whose last quote is older than 5 minutes, one-sided, or
crossed; `quote_eligibility` counts them by reason. Pass
`--quote-usable-only false` to `market_scan` to rank old quotes as well, behind the
current ones.
Other rankings keep such rows by default because their scores use completed
bars. `quote_usable_for_live_trading` tells whether an order could use the quote:
for all rows at once if they agree, otherwise in each row. A quote can be good
enough for a ranking and too old for an order.

Price-change rankings compare the previous completed close with the latest
completed close over exactly one requested `timeframe` bar, which opened at
`bar_as_of`. If the bars of the ranked symbols opened at different times, each row
has its `time` instead, `bar_rank_comparable` is `false`, and the full response has
`bar_as_of_range` and `bar_time_alignment`. Treat those rows as separate session
windows rather than one clock-aligned leaderboard. `usual_change_pct` is the mean
absolute change of the 100 bars before. `--rank-by move_vs_usual` sorts by the
change in units of that mean, which makes calm and volatile symbols comparable.
`--rank-by gap_pct` and the gap presets always use daily bars, including the running
one: `gap_pct`, `gap_date`, and `gap_vs_usual`.
`price_change_pct` in `symbols_describe` is another change: from the
broker's `session_close` to the current quote. If the broker sends no
`session_close`, it is the broker's own `price_change`. `price_change_basis` says
which of the two it is. Describe responses also include the live `bid`, `ask`,
`mid`, and spread metrics used by their freshness and execution-readiness fields.

`market_scan` and `symbols_top_markets` stop after 30 seconds
(`--scan-budget-seconds`). Then the result has the rows so far,
`scan_status=time_budget_exhausted`, and `ranking_complete=false`. `market_scan`
names the rest in `unscanned_symbols`. Bars that MetaTrader still has to download are
asked for again at the end of the scan. Symbols that cannot be judged are grouped by
reason in `failed_symbols` (`evaluation_failures` by leaderboard in
`symbols_top_markets`), with their number and up to ten names.

`symbols_list` rejects non-positive limits. `symbols_top_markets` manages large
filtered universes itself: a partial result has `ranking_scope=partial_global`. Set
`--scan-budget-seconds 0` to wait for an exact one-command global leaderboard;
large stock catalogs can take many minutes because MT5 must activate hidden
quotes serially. Candidate offset/limit controls remain available as advanced
recovery partitions, and those results are labeled `candidate_partition`.
Continue at `candidate_page.next_offset`, which reflects candidates attempted
before any timeout. Keep the same universe and filters, and merge page results
until `candidate_page.has_more` is false. Do not advance by the requested limit
after a partial page: some candidates may not have been attempted yet.

Hidden-symbol activation is temporary. MTData serializes it with visible
Market Watch snapshots across local processes, so concurrent
`symbols_list --universe visible` and default rankings do not observe
internally activated symbols. While one process reads a hidden symbol, the
others may have to wait briefly. After 15 seconds they give up and say so.

### Fetch Market Data
```bash
# Basic candles
mtdata-cli data_fetch_candles EURUSD --timeframe H1 --limit 100

# With indicators
mtdata-cli data_fetch_candles EURUSD --timeframe H1 --limit 100 --indicators "ema(20),rsi(14),macd(12,26,9)"

# Compute ATR from full OHLCV, then return only close plus derived columns
mtdata-cli data_fetch_candles EURUSD --timeframe H1 --limit 100 --indicators "atr(14)" --ohlcv close

# With denoising
mtdata-cli data_fetch_candles EURUSD --timeframe H1 --limit 100 --denoise ema --denoise-params "alpha=0.2"
```

`--ohlcv` is an output projection, not an input restriction. Indicators and
denoise stages receive the full source OHLCV before the requested candle fields
are trimmed; their derived columns remain in the response. The
`processing_pipeline` and `ohlcv_filter` fields disclose that order and selector.

### Generate Forecasts
```bash
# Basic forecast
mtdata-cli forecast_generate EURUSD --timeframe H1 --horizon 12 --method theta

# Volume, with a pretrained model
mtdata-cli forecast_generate EURUSD --method chronos3 --target-spec column=tick_volume --horizon 24

# Simulated paths
mtdata-cli forecast_generate EURUSD --method hmm_mc --ci-alpha 0.05

# Would other settings have forecast better?
mtdata-cli forecast_tune_optuna EURUSD --methods fourier_ols

# Compare timeframes and methods
mtdata-cli forecast_optimize_hints EURUSD --timeframes H1 H4 D1
```

### Backtest Trading Rules
```bash
# Trade a rule on the last 2,000 hourly bars at your broker's real costs
mtdata-cli strategy_backtest EURUSD --strategy sma_cross

# Your own settings, long trades only, and a fixed spread of 1.2 bps per round trip
mtdata-cli strategy_backtest EURUSD --strategy rsi_reversion --rsi-length 14 --oversold 25 --overbought 75 --position-mode long_only --spread-bps 1.2

# Is the result more than luck?
mtdata-cli strategy_validate EURUSD --strategy ema_cross
```

See [Test a trading rule on past prices](STRATEGY_TESTING.md) for the rules, the costs and
how to read the answers.

### Analyze Risk
```bash
# Volatility estimate
mtdata-cli forecast_volatility_estimate EURUSD --horizon 12

# Barrier probability
mtdata-cli forecast_barrier_prob EURUSD --horizon 12 --barrier '{"kind":"tp_sl","unit":"pct","take_profit":0.5,"stop_loss":0.3}'

# Optimize TP/SL
mtdata-cli forecast_barrier_optimize EURUSD --horizon 12
```

### Pre-Trade Snapshot & Session Context
```bash
# One-shot pre-trade snapshot: quote + levels + patterns
mtdata-cli market_snapshot EURUSD --timeframe H1 --json

# Add the optional regime + forecast sections (sections=all)
mtdata-cli market_snapshot EURUSD --timeframe H1 --sections all --horizon 8 --json

# Global exchange status (NYSE, LSE, Tokyo, ...) or one broker symbol's tradability
mtdata-cli market_status --region all --json
mtdata-cli market_status --venue ASX --json
mtdata-cli market_status --symbol EURUSD --json

# Consolidated broker/session context (account, open/pending, quote, computed state)
mtdata-cli trade_session_context EURUSD --json
```

The US exchange view distinguishes `pre_market` (04:00–09:30 ET), regular
`open`, `after_hours` (16:00–20:00 ET), and closed `overnight` periods. Each
market row carries its exchange-local weekday; mixed-region summaries report
`day_of_week: mixed` when venue calendars are on different dates.

For a symbol, `can_open_new_positions` needs an open market and a quote that is at
most a minute old, and `allowed_direction` is what the broker allows: `both`,
`long`, `short`, `close_only`, or `none`. [MARKET.md](MARKET.md) lists the trading
hours that mtdata knows. A quote of the last minute counts more than they do.

`--symbol` always means an exact broker instrument, even when its name matches a
venue ID. Use `--venue` for one of the static exchange calendars. The former
positional venue shorthand is not supported because it collided with valid
broker-symbol names.

### Wait for a candle close or duration

Do not run long waits from the Web UI. See [WAIT_EVENT.md](WAIT_EVENT.md).

```bash
mtdata-cli wait_event EURUSD --timeframe H1 --watch-for '[]' --json
mtdata-cli wait_event EURUSD --max-wait-seconds 30 --watch-for order_filled --json
```

The first command waits for the end of the candle. The second one ends when an order is
filled, and fails if none is within 30 seconds. Give either `--timeframe` or
`--max-wait-seconds`, not both.

### Place Orders
`trade_place` requires `symbol`, `volume`, and `order_type`.

The examples below keep the safe default preview. Omitting `--dry-run` still
previews (`dry_run=true`); only `--dry-run false` submits the order to MT5.
See [TRADING_SAFETY.md](TRADING_SAFETY.md) for the dry-run-first workflow,
account guardrails, and broker behavior.

Public symbol aliases with separators, such as `EUR/USD`, are resolved against
the connected broker catalog before report, session, position/order-read, and
order calls. When the alias is unambiguous, responses use the canonical
broker name in `symbol` and preserve the request spelling in `symbol_input`.
Use the exact broker symbol from `symbols_list` when compact aliases are
ambiguous (for example, when a broker exposes multiple suffixed variants).
Upper and lower case only matter for orders at a broker that lists two names such
as `EURUSDm` and `EURUSDM`: write the one that you mean.

Accepted `order_type` values (case-insensitive; `-` or space is normalized to `_`):
`BUY`, `SELL`, `BUY_LIMIT`, `BUY_STOP`, `BUY_STOP_LIMIT`, `SELL_LIMIT`,
`SELL_STOP`, `SELL_STOP_LIMIT`. MT5 numeric constants and `ORDER_TYPE_*` names
are **not** accepted as input — they only appear when *reading* existing
orders/positions. For stop-limit orders, `--price` is the stop trigger and
`--stop-limit-price` is the limit order price activated after that trigger.

```bash
# Preview a pending order with canonical order_type
mtdata-cli trade_place BTCUSD --volume 0.03 --order-type BUY_LIMIT --price 68750 --stop-loss 67500 --take-profit 72000 --dry-run true

# Case and separators are normalized (buy-stop -> BUY_STOP)
mtdata-cli trade_place BTCUSD --volume 0.03 --order-type buy-stop --price 70200 --stop-loss 69000 --take-profit 73000 --dry-run true

# Preview a stop-limit order with separate trigger and limit prices
mtdata-cli trade_place BTCUSD --volume 0.03 --order-type BUY_STOP_LIMIT --price 70200 --stop-limit-price 70000 --stop-loss 68000 --take-profit 74000 --dry-run true

# Preview a market order after fetching the live quote.
# BUY: stop-loss below bid, take-profit above ask.
# SELL: stop-loss above ask, take-profit below bid.
# Absolute crypto prices expire; substitute levels from market_ticker.
mtdata-cli market_ticker BTCUSD
mtdata-cli trade_place EURUSD --volume 0.01 --order-type BUY --stop-loss 1.00 --take-profit 2.00 --dry-run true
```

### Trade Execution Controls

| Flag | Applies To | Description |
|------|------------|-------------|
| `--dry-run` | `trade_place`, `trade_modify`, `trade_close` | Preview the request without sending it to MT5. |
| `--detail` | `trade_place`, `trade_modify`, `trade_close` | How much the answer shows; `full` adds execution diagnostics. |
| `--stop-limit-price` | `trade_place`, `trade_modify` | Limit leg activated by a stop-limit trigger. |
| `--magic` | `trade_place`, `trade_get_open`, `trade_get_pending`, `trade_close`, `trade_history`, `trade_journal_analyze` | MT5 unsigned 64-bit magic number (`0..18446744073709551615`); zero is a valid exact filter. History and journal filtering happens before pagination and aggregation. |
| `--require-stop-loss` | `trade_place` | Refuse an order without a stop-loss (default `true`). A take-profit is optional. |
| `--deviation` | `trade_place`, `trade_close` | Slippage to allow, in points ([defaults and what it does](TRADING_SAFETY.md#slippage)). |
| `--expiration` | `trade_place`, `trade_modify` | End of a pending order: `"2 hours"`, a date or time, UTC epoch seconds, `DAY`, or `GTC` for none ([more](TRADING_SAFETY.md#when-a-pending-order-ends)). |
| `--idempotency-key` | `trade_place`, `trade_modify`, `trade_close` | A repeated request with the same key does not trade twice ([how it works](TRADING_SAFETY.md#trade_place)). |
| `--target` | `trade_close` | Select `positions` (default), `pending`, or `all_exposure`. |
| `--side` | `trade_get_open`, `trade_close`, `trade_history`, `trade_journal_analyze` | Filter by direction; `trade_close` accepts `BUY`/`LONG` and `SELL`/`SHORT` for open positions only. |
| `--close-all` | `trade_close` | Select the whole account when ticket, symbol, side, and magic are omitted. |
| `--confirm-close-all` | `trade_close` | Confirm any ticketless live bulk operation. |
| `--pnl-filter` | `trade_close`, `trade_get_open` | Filter positions by `all`, `profit`, or `loss`. Swap counts. |
| `--close-priority` | `trade_close`, `trade_get_open` | When multiple positions match, take `loss_first`, `profit_first`, or `largest_first`. |

Every `trade_place`, `trade_modify`, and `trade_close` response includes a
string `request_id` and matching `correlation_id`. The same correlation value
appears in execution logs. A live `trade_place` or `trade_modify` also shows the
number that MetaTrader gave the request, as `mt5_request_id`, with `--detail full` or
after a failure. Idempotent replays expose both the current `correlation_id` and the
original invocation's `original_correlation_id`.

For account-level safety, configure trade guardrails in [ENV_VARS.md](ENV_VARS.md#trade-guardrails) before moving from preview to live execution.

### Close or Modify Positions
Use exact tickets whenever possible. `trade_close` defaults to the `positions`
target and preview mode; set `--dry-run false` explicitly only when you intend a
live close:

```bash
mtdata-cli trade_get_open --json
mtdata-cli trade_modify --ticket 123456789 --stop-loss 60500 --take-profit 62500
mtdata-cli trade_close --ticket 123456789 --volume 0.05 --dry-run true
mtdata-cli trade_close --ticket 987654321 --target pending --dry-run false
mtdata-cli trade_close --symbol EURUSD --side BUY --dry-run true
```

`trade_close` never falls back between positions and pending orders. Use
`--target all_exposure` with `--symbol`, `--magic`, or `--close-all true`. It
cancels orders first, closes positions afterwards, and then looks whether anything is
left ([what the answer says](TRADING_SAFETY.md#what-became-of-a-live-close)). `--side`
restricts only the positions, so it cannot define the scope of both actions alone.

### Review Trade Journal
```bash
mtdata-cli trade_journal_analyze --json
mtdata-cli trade_journal_analyze --start 2026-10-01 --detail standard --breakdown-limit 5 --json
mtdata-cli trade_journal_analyze --symbol EURUSD --side long --json
mtdata-cli trade_journal_analyze --magic 3001 --detail full --json
mtdata-cli trade_history --history-kind deals --side buy --minutes-back 1440 --json
```

Without a period, `trade_journal_analyze` covers the last 30 days, and `trade_history` and
`trade_execution_quality` the last 7. `minutes_back` is capped at 10512000 minutes (20 years).
`trade_history` returns at most 20 rows by default. Set `--limit` for another
page size up to 500. When `pagination.has_more` is true, reuse
`pagination.next_cursor` as `--cursor` with the same history kind, filters,
time controls, and order. The cursor freezes the first page's exact UTC bounds
and expires after one hour; start a fresh query after expiration. Offset and
page-number inputs are not supported because relative windows and changing
account history make them unstable.
Use `--magic` to isolate one strategy on shared accounts.
`--detail summary` returns period aggregates (counts, net P&L for deals, period
bounds) without a row tape.
`--side long|short` selects deals of positions in this direction, `--side buy|sell`
deals in this direction: a sale closes a long position. If one order closes a
position and opens the opposite one, the journal counts it for the closed side.
`side_filter.dimension` names what was selected. Order history accepts only
`buy|sell`.
Order-history `order_type` values use canonical uppercase tokens such as `BUY`
and `SELL_LIMIT`; deal `fill_side` and `position_side` remain lower-case because
they are separate fill-direction and economic-position enums.
For Kelly sizing in `trade_risk_analyze`, provide a `--sizing` JSON object with
`win_rate`, `avg_win`, and `avg_loss` derived from complete trade lifecycles, with
wins and losses in R (multiples of the amount lost at the stop). Do not put the
averages of `trade_journal_analyze` there: they are in your account currency.

### Estimate Portfolio Tail Risk
```bash
mtdata-cli trade_var_cvar_calculate --json
mtdata-cli trade_var_cvar_calculate --symbol EURUSD --horizon-bars 5 --confidence 0.99 --json
```

### Stress Open Positions
```bash
mtdata-cli trade_stress_test --shocks '{"EURUSD":-2.0,"GBPUSD":-1.5}' --json
mtdata-cli trade_stress_test --shocks '{"*":-3.0}' --detail full --json
```

Shock values are percentage price moves. `*` is a fallback for any open-position symbol without an explicit shock. The tool is read-only and reports estimated P&L and equity impact.

### Detect Patterns and Regimes
```bash
# Candlestick patterns
mtdata-cli patterns_detect EURUSD --mode candlestick --robust-only true

# Harmonic Fibonacci-ratio patterns
mtdata-cli patterns_detect EURUSD --mode harmonic

# How volatile is the market now, and does it trend?
mtdata-cli regime_detect EURUSD

# Calm and volatile phases, and the last change of volatility
mtdata-cli regime_detect EURUSD --method hmm
mtdata-cli regime_detect EURUSD --method bocpd
```

### Compare Cross-Symbol Relationships (Exploratory)
```bash
# Rank co-moving symbols with transformed-return correlations
mtdata-cli correlation_matrix "EURUSD,GBPUSD,USDJPY" --timeframe H1 --window-bars 500 --method pearson --transform log_return --json

# Use an explicit MT5 group path instead of naming symbols one-by-one
mtdata-cli correlation_matrix --group "Forex\\Majors" --timeframe H1 --window-bars 500 --limit 120 --method pearson --transform log_return --detail full --json

# Find candidate mean-reverting pairs inside an MT5 group
mtdata-cli cointegration_test --group "Forex\\Majors" --timeframe H1 --window-bars 400 --transform log_level --significance 0.05 --json

# Compare a few symbols directly
mtdata-cli causal_discover_signals "EURUSD,GBPUSD,USDJPY" --timeframe H1 --window-bars 800 --max-lag 5 --transform log_return --significance 0.05

# Pass a single symbol to auto-expand its visible MT5 group (e.g., Forex\\Majors)
mtdata-cli causal_discover_signals EURUSD --timeframe H1 --window-bars 800
```

For `market_scan`, `correlation_matrix`, `cointegration_test`, and
`causal_discover_signals`, use the canonical `symbols` selector for
multi-symbol integrations. `group` remains mutually exclusive with explicit
symbol selectors.

See [CAUSAL_DISCOVERY.md](CAUSAL_DISCOVERY.md) for interpretation and caveats.

---

## Tips

### Quoting JSON on Windows PowerShell

PowerShell 5.1 strips embedded double quotes from native arguments. A documented
JSON value such as `--watch-for '{"type":"price_touch_level","symbol":"EURUSD","level":1.16}'`
arrives as `{type: price_touch_level, ...}` and fails to parse.

Use one of these forms instead:

```powershell
# Escaped inner quotes (PowerShell 5.1)
mtdata-cli wait_event EURUSD --timeframe M1 --watch-for '{\"type\":\"price_touch_level\",\"symbol\":\"EURUSD\",\"level\":1.16}'

# KV form (no JSON quotes)
mtdata-cli wait_event EURUSD --timeframe M1 --watch-for type=price_touch_level,symbol=EURUSD,level=1.16

# PowerShell 7+ / stop-parsing
mtdata-cli wait_event EURUSD --timeframe M1 --% --watch-for {"type":"price_touch_level","symbol":"EURUSD","level":1.16}
```

The same quoting applies to other JSON-or-KV parameters (`--shocks`,
`--sizing`, `--barrier`).

### Pipe Output to jq for JSON Processing
```bash
mtdata-cli forecast_generate EURUSD --json | jq '.forecast'
```

### Save Output to File
```bash
mtdata-cli data_fetch_candles EURUSD --limit 1000 --json > eurusd_data.json
```

### Debug Mode
If a command fails and its answer does not say why, run it again with
`MTDATA_CLI_DEBUG=1`. The answer on stdout stays the same. The log, everything that
libraries write, and the place in the code where the error came from go to stderr:

PowerShell:
```powershell
$env:MTDATA_CLI_DEBUG = "1"
mtdata-cli forecast_generate EURUSD
$env:MTDATA_CLI_DEBUG = $null
```

Bash:
```bash
MTDATA_CLI_DEBUG=1 mtdata-cli forecast_generate EURUSD
```

---

## See Also

- [SETUP.md](SETUP.md) — Installation guide
- [OUTPUT.md](OUTPUT.md) — Response envelope, `detail`/`output_fields`, and error codes
- [TIMESTAMPS.md](TIMESTAMPS.md) — Timezone policy for inputs and output
- [TRADING_SAFETY.md](TRADING_SAFETY.md) — Dry-run-first trading runbook and guardrails
- [EXAMPLE.md](EXAMPLE.md) — Complete workflow example
- [FINVIZ.md](FINVIZ.md) — Fundamental data commands
- [OPTIONS_QUANTLIB.md](OPTIONS_QUANTLIB.md) — Options and QuantLib commands
- [TEMPORAL.md](TEMPORAL.md) — Temporal analysis
- [TROUBLESHOOTING.md](TROUBLESHOOTING.md) — Common issues
