# Environment variables

**Audience:** Operator

**Plain English:** a `.env` file in the project root is a list of settings
(login, timezone, optional safety caps). You do not need most of them on day
one — copy [`.env.example`](../.env.example), which has all of them as comments, those
for orders first. This page explains them.

**Related:** [Setup](SETUP.md) · [Web API](WEB_API.md) · [Timestamps](TIMESTAMPS.md) · [Trading safety](TRADING_SAFETY.md) · [Troubleshooting](TROUBLESHOOTING.md)

Never commit real credentials. Keep `.env` local.

---

## Where the settings come from

Variables of the process, such as the `env` block of an MCP client, come first. A
file adds those that are missing or blank there. mtdata reads the first of these
files:

1. the one that `MTDATA_ENV_FILE` names, with its full path;
2. the nearest `.env` in the folders above the program, which is the one in a
   source checkout, wherever you start mtdata from;
3. the nearest `.env` in the working folder or above it, which an installed
   package finds.

The servers log which file they read, or that there is none.

Programs read the file when they start. If you change it later, they read only the
[limits for orders](#trade-guardrails) and `MTDATA_ORDER_MAGIC` again, before the next
order ([more](TRADING_SAFETY.md#switch-trading-off)). Everything else, such as the account
or a time zone, needs a restart.

**A file of the working folder (3) counts only in part.** An editor starts the MCP server in the
project that is open, which can be somebody else's. So only these lines of it count:

- the account and the clock: `MT5_*`, `CLIENT_TZ`, and `MTDATA_BROKER_TIME_CHECK*`
- trading: `MTDATA_TRADING_ENABLED`, `MTDATA_ORDER_MAGIC`, and the
  [limits for orders](#trade-guardrails)
- the servers: host, port, token, and `*_ALLOW_REMOTE` of both, and `MCP_ALLOWED_HOSTS`

All others do not count, such as `MTDATA_MODEL_STORE`, `MTDATA_OPTIONS_API_KEY`, or `HF_TOKEN`. The log
names them if the file has settings for mtdata. If the file is yours, name it in `MTDATA_ENV_FILE`,
and all of its lines count. A source checkout with its own `.env` is not affected.

A variable without a value counts as not set. `MTDATA_TRADING_ENABLED` is the
exception: without a value it blocks new orders. A value that cannot be read is
never replaced silently where money depends on it. With a wrong account number,
time zone, or offset, programs stop and name the variable. A trade limit or an
`MTDATA_ORDER_MAGIC` that cannot be read, or is negative, blocks all new orders,
and `trade_account_info` and trade previews say which one it is. That includes a
line without `=` in the file, one below a quote that is not closed, and a line with
two settings. The last one happens if you append a setting to a file whose last line
has no line break. The message names the line and the settings, but no value. You can
still close positions then.

A name for orders that mtdata does not know, such as `MTDATA_TRADE_MAX_LOTS`, has
no effect. The log, `trade_account_info`, and every order preview point it out.

---

## MT5 connection

| Variable | Default | Description |
|----------|---------|-------------|
| `MT5_LOGIN` | — | Number of the account |
| `MT5_PASSWORD` | — | Its password, if mtdata shall log in itself |
| `MT5_SERVER` | — | Server of the account |
| `MT5_TIMEOUT` | `30` | Connection timeout in seconds |
| `MT5_TERMINAL_PATH` | — | Full path of `terminal64.exe`. You need it only if you have several terminals, or a portable one that is not found. |

All of these are optional if MT5 is logged in already. mtdata then works with whatever
account is [logged in at the moment](TRADING_SAFETY.md#if-another-account-is-logged-in).
There are two ways to name one:

- **With its password**, mtdata logs in itself, for a computer without a person in front
  of it: set all three. Each program logs the terminal in when it starts, and so does each
  single command. If somebody logs in to another account later, a running server leaves
  the terminal there and refuses everything, until the account is back or you restart
  mtdata. It logs in again only if MetaTrader was closed or has lost its login.
- **Without a password**, mtdata never logs in, but works on this account only: set
  `MT5_LOGIN` and `MT5_SERVER`. On any other account it still reads prices, and refuses
  everything that reads or changes the account. Choose this if you also trade by hand in
  the same terminal.

Any other combination is refused as incomplete. `MT5_TIMEOUT` accepts 1–3600 seconds.

```ini
MT5_LOGIN=12345678
MT5_PASSWORD=your_password
MT5_SERVER=YourBroker-Demo
MT5_TIMEOUT=30
```

`MTDATA_SYMBOL_VISIBILITY_LOCK` names the file with which several mtdata programs
take turns when they show a hidden symbol in Market Watch for a moment. By default
it is in the folder for temporary files. Set it only if programs on the same
terminal use different ones, and then to the same path for all.

---

## Timezone

MetaTrader stamps everything with the clock of your broker's server. mtdata
converts these times to UTC. Tell it the clock, or let it find the clock in the
stored bars ([how](TIMESTAMPS.md#how-mtdata-finds-the-clock)).

| Variable | Default | Description |
|----------|---------|-------------|
| `MT5_SERVER_TZ` | found in the bars | The clock of your broker's server: `America/New_York+7` for most forex brokers, or an IANA timezone such as `Europe/London`. Handles summer time automatically. |
| `MT5_TIME_OFFSET_MINUTES` | `0` | Fixed broker offset from UTC in minutes, at most 14 hours. A non-zero value overrides `MT5_SERVER_TZ`. |
| `MT5_CLIENT_TZ` / `CLIENT_TZ` | not set | Your own IANA timezone, such as `Europe/London`. A few answers then show local times ([which ones](TIMESTAMPS.md#settings)), and the [end of an order](TRADING_SAFETY.md#when-a-pending-order-ends) without a zone counts on this clock. Without it, times are UTC, and assistants have to name the zone of such an end. `CLIENT_TZ` takes precedence if both are set. |

Explicit timezone names are validated during startup. An unknown IANA name is
rejected with the variable name and value instead of silently changing trading
expirations or timestamp presentation to another clock.

Prefer `MT5_SERVER_TZ`, because it knows summer time. If both are set, the fixed
offset wins.

**Which value fits?** Most forex brokers end their trading day at 17:00 in New
York. Their clock shows New York time plus 7 hours: UTC+2 in winter, UTC+3 in
summer, changed on the American dates. That is `America/New_York+7`.
`Europe/Athens` looks the same for most of the year but changes on other days,
so it is an hour off for about four weeks.

```ini
# Option A — timezone name (recommended)
MT5_SERVER_TZ=America/New_York+7

# Option B — fixed offset, for a broker without summer time
MT5_TIME_OFFSET_MINUTES=120
```

---

## Broker Time Verification

Optional runtime check for stale tick/bar data and implausible future UTC timestamps.

| Variable | Default | Description |
|----------|---------|-------------|
| `MTDATA_BROKER_TIME_CHECK` | `false` | Enable live MT5 UTC freshness verification (`1`, `true`, `yes`, or `on`) |
| `MTDATA_BROKER_TIME_CHECK_TTL_SECONDS` | `60` | Cache TTL for the check result (seconds) |

---

## MCP Server

Control what the MCP server offers and how it binds and exposes endpoints. The
first two settings count for every MCP server, the others only for
`mtdata-streamable-http` and `mtdata-sse`.

| Variable | Default | Description |
|----------|---------|-------------|
| `MTDATA_MCP_TOOLS` | `all` | Comma-separated tools or [categories](CLI.md#getting-help) to offer, for example `symbols,data,forecast,trade_get_open`. It [saves room](MCP.md#fewer-tools-more-room) in the conversation and protects nothing. |
| `FASTMCP_LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR` or `CRITICAL` |
| `FASTMCP_HOST` | `127.0.0.1` | Bind address |
| `FASTMCP_PORT` | `8000` | Listen port |
| `FASTMCP_ALLOW_REMOTE` | `false` | Set to `1` to allow non-loopback binds (e.g. `0.0.0.0`) |
| `MCP_AUTH_TOKEN` | — | Token that clients must send as `Authorization: Bearer <token>` or `X-API-Key: <token>`. Optional on loopback. **Required**, with at least 24 characters, when binding to a non-loopback address or if `MCP_ALLOWED_HOSTS` names another computer. ASCII characters only. Create one with `python -c "import secrets; print(secrets.token_urlsafe(32))"`. |
| `MCP_ALLOWED_HOSTS` | — | Comma-separated host names under which clients may ask, besides `localhost` and the bind address. `mt5.example.com:*` means this name with any port or none. Needed behind a proxy and **required** for wildcard binds such as `0.0.0.0`. Other names are refused with HTTP 421. |
| `MCP_ALLOWED_ORIGINS` | — | The same for web pages that call the server, for example `https://app.example.com:*`. Pages from elsewhere get HTTP 403. |
| `FASTMCP_MOUNT_PATH` | — | Path of streamable HTTP instead of `/mcp`. For SSE, a prefix of both paths below. |
| `FASTMCP_SSE_PATH` | `/sse` | Path that SSE clients connect to |
| `FASTMCP_MESSAGE_PATH` | `/message` | Path for the messages of SSE clients, which the server tells them |

---

## Web API

Settings for the FastAPI server that powers the React Web UI.

| Variable | Default | Description |
|----------|---------|-------------|
| `WEBAPI_HOST` | `127.0.0.1` | Bind address |
| `WEBAPI_PORT` | `8000` | Listen port |
| `WEBAPI_ALLOW_REMOTE` | `false` | Set to `1` to allow non-loopback binds |
| `WEBAPI_AUTH_TOKEN` | — | API authentication token. **Required** for every mutation-capable Tools invocation (including dry-run previews) and, with at least 24 characters, when binding to a non-loopback address or behind a proxy. Mutating calls must send `Authorization: Bearer <token>`; read-only calls may also use `X-API-Key`. ASCII characters only. |
| `CORS_ORIGINS` | `http://127.0.0.1:5173,http://localhost:5173` | Comma-separated addresses of web pages that may call the API. Without a token, pages of this computer may do so on any port. Wildcard `*` is rejected when credentials are enabled. |
| `WEBUI_DIST_DIR` | `webui/dist` | Path to the built Web UI static files (`index.html` required). Relative defaults are resolved from the process working directory, then parent directories. Run `mtdata-webapi` from the repository root, or set an absolute path. When missing, `/app` returns enablement guidance instead of a silent skip. |

```ini
# Protect mutation-capable tools on the default loopback bind
WEBAPI_AUTH_TOKEN=replace-with-a-long-random-secret

# Expose the Web API on the local network with auth
WEBAPI_ALLOW_REMOTE=1
WEBAPI_HOST=0.0.0.0
WEBAPI_PORT=9000
CORS_ORIGINS=http://192.168.1.10:5173
```

---

## News Embeddings

A language model can help to decide which related headlines come first in `news`
with a symbol. It is off by default, so an ordinary request never downloads or
starts a model. Once enabled, it is downloaded from HuggingFace at the first use.
With `--detail full`, `matching.embeddings` says whether it is loaded.

| Variable | Default | Description |
|----------|---------|-------------|
| `MTDATA_NEWS_EMBEDDINGS_ENABLED` | `0` | Opt in to loading the embedding backend and model |
| `MTDATA_NEWS_EMBEDDINGS_MODEL` | `Qwen/Qwen3-Embedding-0.6B` | HuggingFace model name |
| `MTDATA_NEWS_EMBEDDINGS_TOP_N` | `50` | How many of the best related headlines the model scores |
| `MTDATA_NEWS_EMBEDDINGS_WEIGHT` | `1.0` | How much the similarity (up to 1) adds to the relevance of a headline (up to 3). `0` turns the model off |
| `MTDATA_NEWS_EMBEDDINGS_TRUNCATE_DIM` | — | Truncate embedding vectors to this dimensionality (model must support Matryoshka) |
| `MTDATA_NEWS_EMBEDDINGS_CACHE_SIZE` | `256` | How many texts the model does not have to read again |
| `MTDATA_NEWS_EMBEDDINGS_HF_TOKEN_ENV_VAR` | `HF_TOKEN` | Name of the env var that holds the HuggingFace token |
| `HF_TOKEN` | — | HuggingFace API token for gated / private models |

---

## Finviz

| Variable | Default | Description |
|----------|---------|-------------|
| `FINVIZ_HTTP_TIMEOUT` | `15.0` | HTTP request timeout in seconds. A request that times out is repeated twice. |
| `FINVIZ_PAGE_LIMIT_MAX` | `500` | Largest `limit` of one answer. A screen reads one Finviz page per 20 rows, a calendar one per 50. |

---

## Options Data

Where option chains come from (`options_expirations`, `options_chain`, `options_heston_calibrate`). Without any of these settings they come from Yahoo. The calculator `options_barrier_price` needs none of them. `options_provider_status` shows the result. See [Options and QuantLib](OPTIONS_QUANTLIB.md).

| Variable | Default | Description |
|----------|---------|-------------|
| `MTDATA_OPTIONS_PROVIDER` | `auto` | `auto` asks Tradier if a key is set, and Yahoo otherwise. `tradier` always asks Tradier first. In both cases Yahoo steps in if Tradier fails. `yahoo` asks only Yahoo, which needs no key but refuses some requests |
| `MTDATA_OPTIONS_API_KEY` | — | API key of Tradier. `TRADIER_TOKEN` and `TRADIER_API_KEY` are accepted as well |
| `MTDATA_OPTIONS_BASE_URL` | `https://api.tradier.com/v1` | Tradier API base URL. |

---

## Forecasting & GPU

| Variable | Default | Description |
|----------|---------|-------------|
| `MTDATA_FORECAST_PROCESS_ISOLATION` | `gpu` | Which forecasts run in a process of their own. `gpu`: those that may use a graphics card, because only the end of a process gives all of its memory back. If the installed PyTorch cannot use one, or the request says `device=cpu`, they run in the server. `all`: every call of a forecast tool. `off`: none. |
| `MTDATA_FORECAST_PROCESS_TIMEOUT_SECONDS` | - | Longest time for a forecast in a process of its own. Forecasts that run in the server have no limit. Without a value, or with `0`, there is none at all. |
| `MTDATA_NF_ACCEL` | auto-detect | `gpu` or `cpu` for the neural methods, which [do not work at the moment](TROUBLESHOOTING.md#neural-forecast-models-unavailable). |
| `CUDA_VISIBLE_DEVICES` | — | The graphics cards that PyTorch may use, for example `0`. |

---

## Async Training & Model Store

Trainings that `forecast_train` and `forecast_generate --async-mode true` start, and the models that they keep. [Background Training & Model Store](FORECAST.md#background-training--model-store) explains both.

| Variable | Default | Description |
|----------|---------|-------------|
| `MTDATA_TRAIN_WORKERS` | `4` | How many trainings each program runs at the same time. Each one is a process of its own. More of them wait in a queue. |
| `MTDATA_HEAVY_LIMIT` | `1` | The same for methods of the category heavy, which have a queue of their own. At the moment, no method that works belongs to it. |
| `MTDATA_FORECAST_JOBS_DB` | `~/.mtdata/forecast/jobs.sqlite` | List of the training jobs of all programs. A job belongs to the program that submitted it and ends with it. |
| `MTDATA_TRAIN_TIMEOUT_FAST_SECONDS` | `120` | Longest training for methods of the category fast, such as `mlf_rf` and `skt_theta`. Values below 1 count as 1. |
| `MTDATA_TRAIN_TIMEOUT_MODERATE_SECONDS` | `600` | The same for the category moderate, such as `sf_autoarima`. |
| `MTDATA_TRAIN_TIMEOUT_HEAVY_SECONDS` | `1800` | The same for the category heavy. |
| `MTDATA_FORECAST_TASK_TTL_SECONDS` | `86400` | How long the list keeps jobs that have ended. Values below 60 count as 60. |
| `MTDATA_MODEL_STORE` | `~/.mtdata/models` | Folder of the stored models, which all programs share. A model file can run code when it is loaded, so nobody else should be able to write to this folder. |
| `MTDATA_MODEL_TTL_DAYS` | `7` | Days without use after which a model expires. The store removes expired models once a day. `0` keeps all of them forever. |

---

## Market Depth

| Variable | Default | Description |
|----------|---------|-------------|
| `MTDATA_ENABLE_MARKET_DEPTH_FETCH` | `false` | Enable the `market_depth_fetch` tool (`1`, `true`, `yes`, or `on`). Disabled by default because it requires Level 2 data from the broker. |

---

## Trading

| Variable | Default | Description |
|----------|---------|-------------|
| `MTDATA_ORDER_MAGIC` | `234000` | Magic number stamped on all orders placed by mtdata. Change this to distinguish mtdata orders from orders placed by other EAs or scripts on the same account. |
| `MTDATA_TRADE_IDEMPOTENCY_DB` | `~/.mtdata/trade_idempotency.sqlite3` | SQLite database with the idempotency keys of `trade_place`, `trade_modify` and `trade_close`. All CLI and server processes that can reach the same MT5 account should use the same path. A relative path starts in `~/.mtdata`. A key belongs to one account (login and server), so several accounts can share the file. It is opened when a live request brings the first key; if that fails, only requests with a key are refused. |
| `MTDATA_TRADE_IDEMPOTENCY_TTL_SECONDS` | `86400` | How long keys keep the answer to their request. Keys of interrupted requests do not expire, because the broker may have carried them out. |

---

## Trade Guardrails

Optional limits that can block `trade_place`, and changes with `trade_modify` that raise the risk or move a pending order, before anything goes to MT5.

| Variable | Default | Description |
|----------|---------|-------------|
| `MTDATA_TRADE_GUARDRAILS_IGNORE_ON_DEMO` | `false` | When `true`, configured guardrails are skipped for demo accounts. Leave unset so demo rehearsals use the same caps as live. Answers then warn of a limit that would have stopped the order on a real account. `MTDATA_TRADING_ENABLED=0` counts on every account. |
| `MTDATA_TRADING_ENABLED` | `true` | Set to `0` / `false` to block all new orders via mtdata, also those of [servers that run already](TRADING_SAFETY.md#switch-trading-off). A blank value blocks them, too. Waiting orders can be cancelled and get a closer stop, but no other price or end. |
| `MTDATA_TRADE_ALLOWED_SYMBOLS` | — | Comma-separated allowlist of tradable symbols, e.g. `EURUSD,BTCUSD,XAUUSD`. When set, symbols outside the list are blocked. |
| `MTDATA_TRADE_BLOCKED_SYMBOLS` | — | Comma-separated blocklist of symbols that mtdata must refuse. Write them as your broker does: `US500` does not block `US500.cash`. `trade_account_info` names those that your broker does not list. |
| `MTDATA_TRADE_MAX_VOLUME` | — | Global max order volume cap. Its old name, `MTDATA_TRADE_SAFETY_MAX_VOLUME`, still counts. |
| `MTDATA_TRADE_MAX_VOLUME_BY_SYMBOL` | — | Per-symbol max volume map. Format: `SYMBOL:VALUE,SYMBOL=VALUE`, e.g. `EURUSD:0.50,BTCUSD=0.03`. |
| `MTDATA_TRADE_SAFETY_REQUIRE_STOP_LOSS` | `false` | Require a stop-loss for guarded orders. Recommended when wallet-risk caps are enabled. |
| `MTDATA_TRADE_SAFETY_MAX_DEVIATION` | — | Maximum allowed MT5 deviation/slippage value in points. Orders without `--deviation` ask for no more than this. |
| `MTDATA_TRADE_SAFETY_REDUCE_ONLY` | `false` | Only allow orders that make a position smaller. Pending orders count together with those that wait already. |
| `MTDATA_TRADE_MIN_MARGIN_LEVEL_PCT` | — | Block an order if the margin level would be below this percentage once it is filled. A pending order counts with the margin that it will need, but each one alone: several waiting orders can go below the limit together. Changes of open positions are compared with the present level. |
| `MTDATA_TRADE_MAX_FLOATING_LOSS` | — | Block orders when current unrealized account loss exceeds this amount. |
| `MTDATA_TRADE_MAX_TOTAL_EXPOSURE_LOTS` | — | Block orders when aggregate open exposure plus the new order would exceed this lot cap. |
| `MTDATA_TRADE_MAX_RISK_PCT_OF_EQUITY` | — | Block orders when quantified portfolio risk after the new trade would exceed this percent of account equity. |
| `MTDATA_TRADE_MAX_RISK_PCT_OF_BALANCE` | — | Same as above, measured against account balance. |
| `MTDATA_TRADE_MAX_RISK_PCT_OF_FREE_MARGIN` | — | Same as above, measured against free margin. |

Notes:

- Wallet-risk caps require a quantifiable stop-loss and valid broker tick metadata.
- Existing position risk is measured from the current mark to each stop, so
  trailed stops still reserve the equity that would be lost from the current
  account state. If the position snapshot is unavailable, snapshot-dependent
  guardrails block the action.
- Wallet-risk guardrails reserve risk from open positions, existing pending
  orders, and the candidate order. They fail closed when any of those records
  lacks a quantifiable stop-loss or valid broker tick metadata.
- Each limit counts as soon as it is set; there is no switch for all of them. A limit of `0` allows nothing.
- [Orders on accounts with one position per symbol](TRADING_SAFETY.md#account-guardrails): what only reduces a position passes the limits on the risk of the account.
- `trade_modify` minds the limits if a change raises the risk or moves a pending order, but not the volume caps, because the volume stays ([details](TRADING_SAFETY.md#trade_modify)). `trade_close` minds no limit.

```ini
# Example trade guardrail setup
MTDATA_TRADING_ENABLED=1
MTDATA_TRADE_ALLOWED_SYMBOLS=EURUSD,BTCUSD,XAUUSD
MTDATA_TRADE_BLOCKED_SYMBOLS=US30
MTDATA_TRADE_MAX_VOLUME=1.0
MTDATA_TRADE_MAX_VOLUME_BY_SYMBOL=EURUSD:0.50,BTCUSD:0.03,XAUUSD:0.10
MTDATA_TRADE_SAFETY_REQUIRE_STOP_LOSS=1
MTDATA_TRADE_SAFETY_MAX_DEVIATION=20
MTDATA_TRADE_MIN_MARGIN_LEVEL_PCT=200
MTDATA_TRADE_MAX_FLOATING_LOSS=1000
MTDATA_TRADE_MAX_TOTAL_EXPOSURE_LOTS=2.0
MTDATA_TRADE_MAX_RISK_PCT_OF_EQUITY=1.5
MTDATA_TRADE_MAX_RISK_PCT_OF_BALANCE=1.25
MTDATA_TRADE_MAX_RISK_PCT_OF_FREE_MARGIN=2.0
```

---

## CLI & Debug

| Variable | Default | Description |
|----------|---------|-------------|
| `MTDATA_OUTPUT_FORMAT` | `toon` | Persistent CLI output format: `toon` or `json`. An explicit `--json` flag takes precedence; other nonblank values are rejected. |
| `MTDATA_CLI_DEBUG` | `false` | Write the log of a command, the output of its libraries and the traceback behind an error to stderr (`1`, `true`, `yes`, or `on`) |
| `NO_COLOR` | — | Disable ANSI color output (any non-empty value). Follows the [no-color.org](https://no-color.org) convention. |

---

## Quick `.env` Template

Copy [`.env.example`](../.env.example) and uncomment what you need.
