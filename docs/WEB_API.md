# Web API

**Audience:** Operator

Local HTTP access to mtdata for dashboards, notebooks, scripts, and apps — and the **bundled chart workspace** served at `/app`.

If you want to *use* the website, start at [WEBUI.md](WEBUI.md). This page is the route reference.

Dedicated chart routes (`/history`, `/forecast/price`, …) are a focused research subset. The Tools invoke path (`POST /api/v1/tools/{name}/invoke`) can run almost the full CLI/MCP catalog. Tune jobs stay CLI/MCP-only. An order goes out only if the request carries the token, the wrapper has `"confirm": true`, and its `arguments` set `"dry_run": false`.

**Base URL:** `http://localhost:8000` (default)

| Versioning | Guidance |
|------------|----------|
| `/api/...` and `/api/v1/...` | Both work for every route below |
| New integrations | Prefer `/api/v1` |
| Examples on this page | Use `/api` for brevity |

**Related:** [Web UI (User)](WEBUI.md) · [Setup](SETUP.md) · [Deployment](DEPLOYMENT.md) · [Env vars](ENV_VARS.md) · [Output contract](OUTPUT.md) · [Trading safety](TRADING_SAFETY.md)

## Quick start

### Start API → open UI

Build the production SPA once with Node.js 22.12 or newer (Node is only required for this step, not at runtime):

```bash
cd webui
npm ci
npm run build
cd ..
mtdata-webapi
```

Then open the chart workspace:

```text
http://127.0.0.1:8000/app/
```

The Python package does not ship generated `webui/dist/` assets. Without a build, REST stays available and `/app` returns a deliberate enablement page (HTML or JSON) with the same commands — not a silent skip or bare framework 404. Run `mtdata-webapi` from the repository root, or override the dist path with an absolute `WEBUI_DIST_DIR`.

### API smoke checks

```bash
curl http://127.0.0.1:8000/api/v1/health
curl "http://127.0.0.1:8000/api/v1/history?symbol=EURUSD&timeframe=H1&limit=50"
```

## Authentication

By default the API binds to `127.0.0.1`. Loopback clients may use read-only
routes and invoke read-only tools without a token. Every invocation of a
mutation-capable tool requires a configured `WEBAPI_AUTH_TOKEN` and a matching
`Authorization: Bearer <token>` header, including `dry_run=true` previews.
Loopback location, `X-API-Key`, and `"confirm": true` do not replace that
credential. The same holds for a forecast with `async_mode=true`, which trains a
model in the background like `forecast_train`, and with `model_cache=reuse`,
which keeps the model that it trains in the
[model store](FORECAST.md#background-training--model-store). Other forecasts need
no token.

While no token is configured, the API answers only requests that name this computer:
`localhost`, `127.0.0.1`, or `[::1]`, on any port. A website that you open
could otherwise point its own name at your computer and read your account, or
keep the terminal busy with an address of the API that it shows as an image.
Such a request gets HTTP 403 with `error_code=web_api_foreign_site`, and so does
a link on another website that leads straight to an address of the API. If your
own page runs elsewhere, list its address in `CORS_ORIGINS`. To call the API by
another name, such as that of your PC, set a token.

If you want remote access, set `WEBAPI_ALLOW_REMOTE=1`, use a non-loopback `WEBAPI_HOST`, and provide a `WEBAPI_AUTH_TOKEN` of at least 24 characters. The server does not start with a shorter one or with the example from this page. When a token is configured, read-only clients may send either:

- `Authorization: Bearer <token>`
- `X-API-Key: <token>`

Mutation-capable Tools calls must use the Bearer form. If the server has no
token configured, those calls fail with HTTP 503 and
`error_code=web_api_mutation_auth_not_configured`. Set a long random value
without accents or umlauts in `.env`, restart `mtdata-webapi`, then enter the
same value in the Web UI **Auth** control or send it in the request:

```ini
WEBAPI_AUTH_TOKEN=replace-with-a-long-random-secret
```

```bash
curl -X POST http://127.0.0.1:8000/api/v1/tools/trade_place/invoke \
  -H "Authorization: Bearer $WEBAPI_AUTH_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"arguments":{"symbol":"EURUSD","volume":0.01,"order_type":"BUY","stop_loss":1.0,"dry_run":true},"confirm":false}'
```

The bundled Web UI has an **Auth** control in the chart toolbar. Enter the
same token there after the page loads. The token is held only in the current
tab's JavaScript memory, is attached as a Bearer token to API requests, and is
cleared by a page reload or the control's **Clear** action. It is never embedded
in the Vite build or written to browser storage.

Credentialed CORS requests require explicit origins. `CORS_ORIGINS=*` is rejected.

Security checklist for remote access:

- Keep the default local bind (`127.0.0.1`) unless another machine must connect.
- Set `WEBAPI_AUTH_TOKEN` before invoking any mutation-capable tool or using `WEBAPI_ALLOW_REMOTE=1`.
- Set it before you put a [proxy](DEPLOYMENT.md#clients-on-other-computers) in front of the API, too. Some
  proxies, such as nginx without further settings, make everybody look like a program on this computer.
  Requests that name a proxy need a token of at least 24 characters.
- Use explicit `CORS_ORIGINS`; do not rely on browser defaults.
- Treat API access as sensitive because endpoints can expose account, symbol, and market context from the running MT5 terminal.

### Open without a token

These addresses answer everybody who can reach the server, also if a token is
set. They show nothing of your account.

| Address | What it shows |
|---------|---------------|
| `/`, `/health` | That the server runs, and which version. |
| `/ready` | Whether it reaches MetaTrader. |
| `/app/` | The chart workspace. Its requests for data need the token. |
| `/docs`, `/redoc`, `/openapi.json` | All routes with their parameters. |

`/docs` is a page on which you can also try the routes: open
`http://127.0.0.1:8000/docs`, and enter a token with **Authorize**. The browser
loads parts of that page from the internet.

## Response Style

Responses are JSON. Most endpoints return compact, UI-oriented payloads rather than the full CLI/MCP output contract. Use the `detail=full` request parameter for richer historical rows or method diagnostics. The catalogs `/methods`, `/models`, and `/tools` name the chosen level in `detail_level`.

Every response includes `X-Request-ID`. Clients may supply a log-safe identifier
in the same request header (1–128 letters, digits, `.`, `_`, `:`, or `-`); the
server otherwise generates one. Error envelopes and request-scoped operation
logs use that same identifier so a failed HTTP call can be traced end to end.
Failures always return JSON with the same fields at the top level:
`{success: false, error, error_code, request_id, operation}`, and `details` or
`remediation` where they help. `error` says in a sentence what is wrong. The
status follows from `error_code`, in the same way on every route:

| Status | Meaning |
|--------|---------|
| 400 | The tool could not do it, for example because there is too little history, or the broker refused an order. |
| 401, 403 | The token or the address of the caller is missing or wrong, see [Authentication](#authentication). |
| 404 | No such symbol, ticket, model, or tool, or no levels found. |
| 409 | An order with the same `Idempotency-Key` is still running. |
| 413 | The request is longer than 4 MB. |
| 422 | The request is wrong and would fail again: a number outside its limits, too many symbols, a period in the future, an order without its stop, a missing `confirm`. For a wrong name or value, `error_code` is `invalid_input` and `details.issues` lists the fields. A misspelt name is refused, too: the text says what you probably meant, and `valid_arguments` lists all names. |
| 500 | A bug. The server log has the cause under the `request_id`. |
| 501 | A Python package that the method needs is not installed. |
| 502 | A provider of news, calendars, or options failed. |
| 503 | MetaTrader is closed, has lost its broker, has no quote, does not hand out its positions or orders, or is still loading the newest bars. Try again later. With `mt5_clock_error`, a clock has to be [corrected](TIMESTAMPS.md#how-mtdata-finds-the-clock) first. |
| 504 | Something took too long. |

After a 400 or 422, read `error` and change the request. Repeating it as it is rarely helps.

## Endpoints

### Health / UI

#### `GET /`
Basic health check. Returns JSON, not the SPA.

#### `GET /health`
The same answer as `/`:

```json
{"service": "mtdata-webui", "status": "ok", "version": "0.1.0", "webui_commit": "689649514c7f981140458c05568a056e62a2afe0"}
```

`webui_commit` is the last commit that changed `webui/` in the checkout, read when the server started. The chart page
compares it with the one that it was built from, and says so if they differ. Without a checkout or without git the
field is missing.

#### `GET /ready`
Readiness probe. Returns HTTP 200 when the terminal runs and is connected to the broker, and HTTP 503 otherwise. It never starts a closed terminal, as tools do. Also available at `GET /api/ready` and `GET /api/v1/ready`.

#### `GET /app` · `GET /app/`
Serves the production chart workspace when `webui/dist/index.html` exists (or `WEBUI_DIST_DIR`). Asset URLs use the `/app/` base. If the dist is missing, responds with HTTP 503 and a professional enablement page (HTML by default; JSON when `Accept: application/json`) describing `npm run build` and restart.

#### `GET /api/health`
API liveness check. Also available at `GET /api/v1/health`.

### Market Data

#### `GET /api/instruments`
Search for available trading symbols.

- **Query Params:**
  - `search` (string, optional): Search query for symbol name/description.
  - `limit` (int, optional): Max results to return.
- **Response:** Items use `symbol`, `group`, and `description`; pass `symbol`
  directly to history, tick, and analysis routes.

#### `GET /api/timeframes`
Get supported timeframes.

#### `GET /api/history`
Fetch OHLCV candles for a symbol.

- **Query Params:**
  - `symbol` (string, required): e.g., "EURUSD".
  - `timeframe` (string): Default "H1".
  - `limit` (int): Number of bars, at most 100,000. By default the latest 20, or with `start`
    all of the period up to 300, like the data tool.
  - `start`, `end` (string, optional): ISO dates or relative strings.
  - `cursor` (string, optional): If a range has more bars than `limit`, the answer has
    `pagination.next_cursor`. Repeat the request with it to get the next bars.
  - `ohlcv` (string): Column selector (default "ohlc").
  - `include_spread` (bool): Append `spread_low` (price) and `spread_low_points` (points), the
    lowest spread inside each bar. The usual spread is higher, so this is not the cost of a trade.
  - `include_incomplete` (bool): Include the latest forming candle.
  - `allow_stale` (bool): Return the newest bars that MT5 has, even if quotes show
    that later bars are missing or the terminal has lost its broker (default
    `false`: such a request is refused with 503 and `data_fetch_candles_stale_data`).
    Old bars do not suit live decisions.
  - `timestamp_format` (`epoch` | `iso` | `iso_utc`): Requested timestamp encoding for
    returned rows. Default `iso_utc` (UTC `Z` strings). `iso` renders rows in
    `CLIENT_TZ`.
  - `detail` (`compact` | `standard` | `summary` | `full`): Use `full` for diagnostics and runtime metadata.
  - `indicators` (string, optional): Same compact spec as `data_fetch_candles` (for example `EMA(20), EMA(50), RSI(14), MACD(12,26,9)`). Extra numeric columns are attached to each row using the display-normalized names (`ema_20`, `rsi_14`, `macd_12_26_9`, `macd_h_12_26_9`, `macd_s_12_26_9`).
  - `denoise_method` (string, optional): Apply denoising (e.g., "ema").
  - `denoise_params` (string, optional): JSON or comma-separated `k=v` denoising settings. Both forms accept `when`, `causality`, `keep_original`, and `columns`; other keys are method parameters. Use JSON for multiple columns.
- **Response Notes:**
  - Response `timestamp_format` describes the actual row representation as
    `iso_utc`, `iso_offset`, or `epoch_seconds`; see
    [OUTPUT.md](OUTPUT.md#market-data-timestamps).
  - `price_precision` is the number of decimals of a price.
  - Compact responses expose `server_utc_offset_seconds` when available.
    `detail=full` includes the full runtime timezone tree under
    `meta.runtime.timezone`. The legacy `used` compatibility field is not emitted.
  - When `indicators` is set, compact responses keep the extra row columns plus
    `indicator_columns` (added names) and `indicators_spec` (normalized request).
    Unknown names fail the request; they are not silently dropped.

#### `GET /api/tick`
Get the latest quote using the same compact schema as `market_ticker`, including
mid/spread, its `time`, and the `usable_for_live_trading` gate. `detail=full` adds
`time_epoch`, the time in seconds.
Healthy freshness telemetry is omitted; stale, closed, crossed, or conflicting
quotes carry structured `warnings`.
Unavailable FX `last` and volume values are omitted rather than represented as zero.

- **Query Params:**
  - `symbol` (string, required).
  - `detail` (`compact` | `standard` | `summary` | `full`): Response detail
    level (default `compact`).

### Analysis

#### `GET /api/pivots`
Calculate pivot points.

- **Query Params:**
  - `symbol` (string, required).
  - `timeframe` (string): Default "D1", the last complete day.
  - `method` (string): "classic", "fibonacci", "woodie", "camarilla", "demark".
  - `detail` (`compact` | `standard` | `summary` | `full`): Response detail
    level (default `compact`).

#### `GET /api/confluence`

Zones in which levels of different kinds lie close together, nearest first, as the tool lists them. They are a map,
not a signal; [LEVELS.md](LEVELS.md#confluence_levels) explains the fields.

- **Query:** `symbol` (required), `pivot_timeframe` (default `D1`), `sr_timeframe` (default `auto`).

#### `GET /api/volume-profile`

Prices at which most volume traded. The answer is that of the tool;
[LEVELS.md](LEVELS.md#volume_profile_levels) explains the parameters and fields.

- **Query:** `symbol` (required), and the parameters of `volume_profile_levels`. Without a `start` it covers
  200 bars of `timeframe` (default `H1`).
- **Response:** `poc`, `vah`, and `val`, and the `window` that they cover. `profile_source=m1_bars` means that they
  are estimated from one-minute bars, as `note` explains. `detail=standard` or `full` adds the volume of each price
  range in `buckets`.

#### `GET /api/exposure`

Your open positions and waiting orders of one symbol, to draw them on a chart. It only reads.

- **Query:** `symbol` (required).
- **Response:** `positions` and `pending`, each with `ticket`, `type`, `volume`, `price`, and `sl` and `tp` if they
  are set. `price` is where you entered or where the order waits, never the current price. A stop-limit order also has
  `stop_limit_price`, the price of the limit order that it places once `price` is reached. If there are more than 500,
  you get the newest 500, and `positions_total` or `pending_total` says how many there are.

#### `GET /api/radar`

Batched watchlist rows for the chart workspace. Cap is 20 symbols.

- **Query:** `symbols` (comma-separated; omit to seed majors / top markets),
  `timeframe` (default `H1`), `rank_by` (`watchlist` keeps requested order;
  `live_price_change_pct` and `abs_live_price_change_pct` rank by the running
  bar: from the last complete close to the current bid), `limit` (1–20).
- A row has `bid`, `ask`, and `mid`; `last` only if the broker sends the price of the last trade.
- What is equal in all rows stands once beside `rows`, for example
  `quote_freshness_reason: market_closed` on weekends.
  `quote_not_live_ready` and `quote_usable_for_live_trading` are always in the rows.
- Unusable quotes stay in ordinary watchlists and are marked
  `quote_not_live_ready`; live-change rankings exclude them.
- A symbol without a row is in `missing_symbols` if the broker does not have it, and
  otherwise in `unavailable_symbols`. `failed_symbols` and `warnings` say why.

#### `GET /api/session-strip`

A few numbers for the header of a page: `account` (server, equity, balance),
`exposure_count` (all open positions), and, for a symbol, `market_status`. If one
of them cannot be read, the others still come, and `failed_sections` gives the
reason.

- **Query:** `symbol` (optional).

#### `GET /api/news`

The ten best rows of the [news tool](NEWS.md), as one list `items` in the order
of the tool: news about the symbol stand first, if there are any. Each row has
`title`, `source`, `kind`, and `relative_time` such as "in 30 minutes".
`published_at` tells when a headline came out (`publication_date` if only the
day is known), `scheduled_at` when a release is due, and `impact` how much it
can move the market. `bucket` says why the row is there. The next releases have
`upcoming_events` there and can stand below several headlines.

- **Query:** `symbol` (optional).

The server asks news websites for each request, so do not poll it more often
than every few minutes.

#### `POST /api/trade-ideas`

Plan a trade at the current quote: stop, target, volume, costs and odds. It
never sends an order. [TRADE_IDEAS.md](TRADE_IDEAS.md) explains the fields.

- **Body:** `symbol` (required), `timeframe` (default `H1`), `horizon` (default
  `12`), `direction` (`auto` / `long` / `short`), `take_profit_pct` and
  `stop_loss_pct` (default: one typical move), `risk_pct` (default `0.5`),
  `commission_bps_per_side` (default: the average of your own deals),
  `slippage_bps` (default `0.2`), `as_of`, `detail`.
- **Response:** `decision` in words and `order_ready`. With a side, the plan and
  `order`, the arguments for `trade_place`, if nothing speaks against them. With
  `auto`, one row per side in `plans`. What speaks against an order is in
  `blockers`, with status `200`. Without a connection to MetaTrader the status is
  `503`.

Also available at `POST /api/v1/trade-ideas`.

#### `GET /api/support-resistance`
Show the prices nearest to the current one at which price turned before. They are
a map, not a signal; [LEVELS.md](LEVELS.md#support_resistance_levels) explains
the fields and what a test on 14 markets showed.

- **Query Params** (defaults of the `support_resistance_levels` tool):
  - `symbol` (string, required).
  - `timeframe` (string): Default `H1`. Pass `auto` to merge levels from `M15`, `H1`, `H4`, and `D1`.
  - `lookback` (int): Bars to search per timeframe (default `500`).
  - `tolerance_pct` (float, optional): How far apart the touches of one level may be, in percent of the
    price. Leave it out for half an ATR(14); `0` joins equal prices only.
  - `min_touches` (int): Touches that a level needs (default `2`).
  - `max_levels` (int): Levels per side (default `4`).
  - `max_distance_pct` (float, optional): Leave out levels that are further away than this.
  - `detail` (`compact` | `standard` | `summary` | `full`): Response detail level (default `compact`).
- **Response:**
  - `supports`, `resistances`, and `ranges` (zones that contain the price), nearest first. Each level has
    `value`, `zone_low`, `zone_high`, `distance_pct`, `distance_atr`, `touches`, `last_touch`, `status`
    (`intact`, `broken`, or `role_reversal`), `crossings`, and `last_crossing`.
  - `current_price` (the bid), `spread`, `atr`, `tolerance` (the width that was used, and what it is based
    on), `lookback_bars`, and `scan_window`.
  - `detail=standard` adds `first_touch`, `side`, and `per_timeframe` for `auto`. `detail=full` adds
    `fibonacci`: retracements and extensions of the latest swing that contains the price.

#### `GET /api/denoise/methods`
List available denoising algorithms and their parameters.

#### `GET /api/denoise/wavelets`
List available wavelet families/names (when PyWavelets is installed).

#### `GET /api/dimred/methods`
List the methods of `dimred`, such as PCA, with their settings, defaults and meanings.

### Forecasting

#### `GET /api/methods`
List available forecasting models, their requirements, and their `params`. A parameter with `choices`, such as
`trend` of `ets`, takes no other values.

- **Query Params:** `detail` (`compact` | `standard` | `summary` | `full`,
  default `compact`).

#### `GET /api/models`
List trained model artifacts currently available in the model store.

- **Query Params:** `method` (optional method-name filter), `limit` (default
  100, at most 500), `offset` (default 0), and `detail` (response detail level;
  default `compact`)
- **Default response:** compact model rows plus `count` (the rows in this
  answer), `pagination` (`pagination.total` counts all models), `detail_level`,
  and `success`; request `detail=full` for storage paths, timestamps, TTL, and
  artifact-size diagnostics.

#### `GET /api/volatility/methods`
List available volatility models and their requirements.

#### `POST /api/forecast/price`
Generate price forecasts.

**Body (JSON):**
```json
{
  "symbol": "EURUSD",
  "timeframe": "H1",
  "library": "native",
  "method": "theta",
  "horizon": 12,
  "lookback": null,
  "as_of": null,
  "start": null,
  "end": null,
  "params": {},
  "ci_alpha": 0.1,
  "quantity": "price",
  "denoise": {
    "method": "ema",
    "params": {"alpha": 0.2}
  },
  "features": null,
  "dimred": null,
  "target_spec": null,
  "async_mode": false,
  "model_id": null,
  "detail": "compact"
}
```

- `library` supports the same forecast libraries exposed by the forecast tool:
  `native`, `statsforecast`, `sktime`, `mlforecast`, and `pretrained`.
- `ci_alpha` is the chance that a price ends outside the [range](forecast/UNCERTAINTY.md).
  Without it, prices and returns get a 90% range; `0` turns it off.
- Use `as_of` for a point-in-time cutoff, or `start` / `end` for the period to
  learn from, but not both. Without an `end`, the period runs to the latest
  closed bar.
- `async_mode=true` trains the model in the background and answers at once with
  HTTP 202 and a `task_id`. It needs the [token as a Bearer header](#authentication).
  The tool `forecast_task_wait` then returns the forecast as `forecast_answer`.
  If the same model is being trained already, you get the task of the earlier
  request.
- `model_cache=reuse` keeps the model that it trains for later requests. It needs the
  token as a Bearer header, too.
- `model_id` reuses a compatible stored artifact instead of training a new
  one. Use `detail=full` when you need model and runtime diagnostics.

#### `POST /api/forecast/volatility`
Generate volatility forecasts.

**Body (JSON):**
```json
{
  "symbol": "EURUSD",
  "timeframe": "H1",
  "horizon": 1,
  "method": "adaptive",
  "proxy": null,
  "params": null,
  "as_of": null,
  "start": null,
  "end": null,
  "denoise": null,
  "detail": "compact"
}
```

The answer starts with `expected_move`, the usual size of the move over the horizon in
units of the price. `volatility_horizon` is the same as a fraction of `last_price`.
`detail=standard` adds the bars behind the estimate and the yearly scaling, and
`detail=full` also the settings and diagnostics of the method.

Use `as_of` or a `start` / `end` range, not both. `proxy` applies to
`arima`, `sarima`, `ets` and `theta` only, and is `abs_return` unless you set it.

#### `GET /api/tools`
List registered MCP tools for the Web UI runner (bootstraps the full tool surface).

- **Query Params:** `category` (canonical catalog ID), `search` (plain words such as `cancel order`, best match first), `detail` (`compact`|`standard`|`full`, default `compact`), `include_fields` (bool), `limit` (default 20, max 1000), `offset` (default 0)
- Unknown `category` or `detail` values return HTTP 422 with the parameter name and valid values. An empty `tools` array is reserved for a valid filter that matched nothing.
- **Response:** a page of tools with top-level `detail_level`, `surface` (`dedicated_ui`|`generic_runner`|`intentional_omit`) and `safety` metadata, plus `pagination` (`total`, `returned`, `offset`, `limit`, `has_more`, `more_available`). `categories` and `surfaces` cover the full filtered set, not only the current page.

#### `GET /api/tools/{tool_name}`
Return one tool for the form runner.

- **Query Params:** `detail` (`compact`|`standard`|`full`, default `compact`), `include_fields` (bool, default `true`)
- Compact keeps `name`, `description`, `safety`, and the canonical `input_schema` used to build the form. The wrapper reports the selected mode as `detail_level`. `detail=full` adds the module and the version of the schema. How the command line spells the parameters is in `mtdata-cli tools_list --detail full`. Set `include_fields=false` to omit `input_schema`.

#### `POST /api/tools/{tool_name}/invoke`
Invoke a registered tool.

```json
{
  "arguments": {
    "symbol": "EURUSD",
    "timeframe": "H1",
    "detail": "full",
    "output_fields": "symbol,summary"
  },
  "confirm": false
}
```

Generic invocation uses the shared structured-output contract. Output is compact
by default; `detail=full` requests richer sections and adds related-tool
suggestions when the tool defines them. `output_fields` accepts comma-separated
names or dotted paths and keeps the standard envelope fields alongside each
match.

Arguments are checked against the `input_schema` of the tool before it runs. A
misspelt name or choice, or a number outside its limits, is a 422 whose text
says what is allowed. MCP and the command line give the same `error_code`.

`forecast_tune_genetic`, `forecast_tune_optuna`, and `wait_event` are cataloged
as `intentional_omit`: they can run longer than an HTTP request, and nobody can
cancel them there. Run those tools through CLI or MCP instead.

To look for better forecast settings over HTTP, use `forecast_optimize_hints`
with one timeframe, for example `"timeframes": ["H1"]`. That is the search of
`forecast_tune_optuna`. The search ends after 45 seconds unless you set
`max_search_time_seconds`, and `warnings` say how far it got. Forecasts with the
default settings and the check of the best ones come on top, so allow for more
time in all.

Bearer authentication is required for every invocation whose tool can mutate
trading or stored state, even when that request is a dry-run preview.
`"confirm": true` is a separate intent gate required only when the invocation
can actually mutate state.
Trade tools and destructive model/task tools that expose `dry_run` default
to preview (`dry_run=true`, including when the flag is omitted) and do
not need confirm. Live submission needs both `"dry_run": false` inside
`arguments` and `"confirm": true`, and remains subject to account
guardrails. `forecast_task_cancel` has no dry-run flag, so it always
needs confirm. See [TRADING_SAFETY.md](TRADING_SAFETY.md) and
[WEBUI_TOOL_COVERAGE.md](WEBUI_TOOL_COVERAGE.md).

**Read `success` after a live order, not only the status.** Once the broker has
accepted a request, the answer is HTTP 200, also if something went wrong
afterwards. An error status would make you, or your HTTP library, send the order
again. Then `success` is `false`, and `result` says what is known:

- `execution_status=complete` with `error_code=protection_not_verified`: the
  position is open, but its stop loss or take profit could not be confirmed.
- `error_code=order_send_ambiguous`: nobody knows yet whether the order was
  carried out. Look at `trade_get_open`, `trade_get_pending`, and
  `trade_history` before you do anything else.
- `partial_failure=true` after a `trade_close` without a ticket: some positions or
  orders are still there. `positions_left` and `pending_orders_left` name them.

Statuses 502, 503, and 504, which many HTTP libraries repeat by themselves, mean
for an order that nothing was sent. If a proxy stands between you and the server,
it may use them for other reasons, so do not send orders through it without a key.

An order that had to wait for more than 30 seconds, because MetaTrader or the server
was busy, is not sent any more: HTTP 400 with `error_code=cancelled_before_send` and
`order_sent=false`. Its key stays free. Check the price before you send it again.
[Closes and closer stops](TRADING_SAFETY.md#trade_place) go out however late.

**Give each live order a key of its own.** If the connection breaks before you
have the answer, the order goes out all the same, and you cannot know. Send the
header `Idempotency-Key` with any text that you use for this order only, and
repeat the request with the same key: instead of a second order, you then learn what the
first one did and how things are now, with `duplicate=true` and `order_sent=false`. If
the broker had refused the first request, or nothing had been sent, the order is sent
now. HTTP 409 means that the first request is still running, so ask again in a moment.
If the 409 stays, the server stopped in the middle, and mtdata does not find the order:
look at your positions and orders, and use a new key only if it was not carried out. The
same key with other `arguments`, or for another tool, is refused. The argument
`idempotency_key` does the same and counts
if you send both. Keys work for `trade_place`, `trade_modify`, and
`trade_close`, and are kept for [24 hours](ENV_VARS.md).

A successful invoke returns HTTP 200 with `{success: true, tool, surface, result}`.
Every other failed invoke returns HTTP 4xx/5xx with the canonical error envelope at
the top level: `{success: false, error, error_code, operation, request_id}`.
The envelope may include `details`. A failed live `trade_close` also has a `result`
there, but only a word, such as `not_closed`. Confirmation blocks use
`error_code=confirmation_required`
and keep `requires_confirmation`, `safety`, and `hint` under `details`. Unknown
tools use `error_code=tool_not_found`, and long-running tools that the route omits
get 403. All other statuses are those of the [table above](#response-style). The
wrapper never reports `success=true` around a failed domain result.

`forecast_task_wait` answers 200 with `status=running` or `pending` if the task
goes on after the wait, which takes 60 seconds at most. Call it again until the
status is `completed`, `failed`, or `cancelled`.

#### `POST /api/backtest`
[Test forecast methods on past prices](forecast/BACKTESTING.md). Only `symbol` is required.
Omitted settings, or `null`, are chosen automatically, and costs are then the broker's real ones.

**Body (JSON):**
```json
{
  "symbol": "EURUSD",
  "timeframe": "H1",
  "horizon": 12,
  "steps": null,
  "spacing": null,
  "methods": ["theta", "holt"],
  "params_per_method": {"holt": {"damped": false}},
  "quantity": "price",
  "denoise": null,
  "params": null,
  "features": null,
  "dimred": null,
  "spread_bps": null,
  "slippage_bps": 0.2,
  "commission_bps_per_side": null,
  "trade_threshold": null,
  "detail": "compact"
}
```

The compact answer has the `recommendation` and one row for each method in `ranked_methods`.
Use `detail=full` for every forecast and trade in `results`.

## Running the Server

Start the API server using the packaged entry point:

```bash
mtdata-webapi
```

Or directly via Uvicorn (if installed):
```bash
uvicorn mtdata.core.web_api:app --host 127.0.0.1 --port 8000 --loop asyncio:SelectorEventLoop
```

Do not leave out `--loop` with Python before 3.14.11, or with 3.15.0 to 3.15.2.
On Windows, such a server stops taking connections for good after a client has
dropped one at the wrong moment, although it still seems to run.
`mtdata-webapi` chooses the right loop by itself.

## Configuration

Control the server host and port via environment variables:

- `WEBAPI_HOST`: Bind address (default `127.0.0.1`).
- `WEBAPI_PORT`: Listen port (default `8000`).
- `WEBAPI_ALLOW_REMOTE`: Set to `1` to allow non-loopback binds.
- `WEBAPI_AUTH_TOKEN`: Bearer/API key token required for authenticated API access.
- `CORS_ORIGINS`: Comma-separated list of explicit allowed origins.
- `WEBUI_DIST_DIR`: Override the built SPA directory (default `webui/dist`, resolved from the process working directory). Use an absolute path when launching outside the repository root.

---

## See also

- [SETUP.md](SETUP.md) — Install and run modes
- [DEPLOYMENT.md](DEPLOYMENT.md) — Long-lived local service
- [CLI.md](CLI.md) — Full tool surface via CLI
- [OUTPUT.md](OUTPUT.md) — Shared payload contract
- [TROUBLESHOOTING.md](TROUBLESHOOTING.md) — Common issues
