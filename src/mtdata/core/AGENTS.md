# core/ — API-Facing Layer

All MCP tools, CLI commands, web API endpoints, and server transport logic live here. This is the largest module.

## FILE MAP

### MCP Tools (one file per domain)

| File | Lines | Domain |
|------|-------|--------|
| `data/` | — | Data fetch tools (candles, ticks, wait events) |
| `forecast.py` | 1997 | Forecast generation, backtest and tuning tools |
| `forecast_tasks.py` | — | Forecast training/task/model-store tools |
| `analytics.py` | — | Advanced analytics, strategy validation, portfolio risk |
| `diagnostics.py` | — | Health checks for price history. The statistics are in `analytics/cycles.py`, `bar_outliers.py` and `volatility_cones.py`, and in `utils/stationarity.py` |
| `denoise.py` | — | Denoising catalog tools |
| `trading/` | — | Trading tool entry points |
| `patterns.py` | 135 | Pattern detection tools |
| `regime/` | — | `regime_detect`: `api.py` (the tool, and which bars it reads), `settings.py` (what each method may be told, default histories), `answers.py` (what each method says). The measures are in `analytics/market_state.py`, `volatility_phases.py` and `volatility_changes.py` |
| `temporal.py` | 477 | Compares hours, sessions, weekdays and months. The statistics are in `analytics/time_groups.py` |
| `causal/` | — | Relations between symbols: one file for each tool, `requests.py`, and in `common.py` what all four do: choose the symbols, load their bars since a common start, and say what is missing. The statistics are in `analytics/comovement.py` and `analytics/cointegration.py`, the bars come through `analytics/shared_history.py` |
| `calendar.py` | — | Provider-agnostic economic/earnings calendar |
| `equity_profile.py` | — | US-issuer dossier |
| `screener.py` | — | Equity screener |
| `asset_performance.py` | — | Delayed cross-asset performance context |
| `finviz/` | — | Internal Finviz adapters (not MCP-catalogued): news, calendar, screen, fundamentals, insider, markets |
| `indicators.py` | 826 | Indicator computation tools |
| `market_depth.py` | 1116 | Market depth tools |
| `market_snapshot.py` | — | Unified market snapshot tools |
| `market_status.py` | — | Market/session status tools |
| `options.py`, `options_use_cases.py` | — | Options tools and checks of their input; which contracts to show and how good the quotes are |
| `symbols/` | — | Symbol listing/search/scan tools; `analytics/market_scan.py` reads and ranks the symbols |
| `labels.py` | 340 | What came first after each past bar. The trades are in `analytics/barrier_labels.py` |
| `pivot.py` | 655 | Pivot, support/resistance and confluence tools |
| `volume_profile.py` | — | Volume profile tools |
| `level_inputs.py` | — | What the level tools share: live price, bars, checks and errors |
| `news.py` | — | Unified news tools |
| `report/` | — | Report tool entry points |
| `tools.py` | — | Tool catalog/listing tools |

### Trading (split by concern)

| File | Lines | Purpose |
|------|-------|---------|
| `trading/use_cases/` | — | Orchestration layer (place, modify, close, history, query, risk) |
| `trading/use_cases/keys.py` | — | Idempotency keys: runs a live request once per key |
| `trading/prepare.py` | — | Every check of a new order and the request for it, the same for preview and live; levels of changed orders |
| `trading/orders.py` | 550 | Sends new orders and describes what became of them |
| `trading/refusals.py` | — | What the broker's return codes mean, and what to do |
| `trading/outcome.py` | — | Looks for an order if the reply of the broker does not say what became of it |
| `trading/protection.py` | — | Finds a new position and makes sure that it has its stop and target |
| `trading/execution.py` | 740 | Changes positions and pending orders. A pending order with another price, limit or end minds the limits of a new one |
| `trading/closing.py` | — | Closes positions and cancels orders: which ones, the requests, and what became of them |
| `trading/book.py` | — | Reads what is open and waiting, and explains what has become of a ticket |
| `trading/positions.py` | 1121 | Answers of trade_get_open and trade_get_pending, rows of trade_history |
| `trading/journal.py` | — | trade_journal_analyze: follows positions through their deals and adds up what they brought |
| `trading/risk.py` | 102 | Tools about risk. The work is in `use_cases/risk.py`, the statistics are in `../analytics/return_scenarios.py` |
| `trading/sizing.py` | — | What a price move is worth, the Kelly formula, and the largest volume that fits |
| `trading/validation.py` | 825 | Input validation |
| `trading/gateway.py` | 185 | MT5 trade API wrapper, and the refusal after another account was logged in |
| `trading/account.py` | 459 | Account info queries |
| `trading/common.py` | 381 | Shared trading types |
| `trading/comments.py` | 33 | Comments of orders and closes: cut to what MetaTrader takes, and what to say if one changes |
| `trading/time.py` | 302 | Trading time helpers |
| `trading/requests.py` | 863 | Request models |
| `trading/ideas.py` | — | Preview-only trade-idea composer |
| `trading/ideas_requests.py` | — | Trade-idea request model |

### Reports

| File | Lines | Purpose |
|------|-------|---------|
| `report/` | — | Report tool entry points |
| `report/use_cases.py` | 3027 | Report orchestration |
| `report/utils.py` | 1506 | Report helper functions |
| `report/shared.py` | 39 | Shared report types |
| `report/requests.py` | 296 | Report request models |
| `report_templates/` | 9 files | Template implementations (basic.py = 944 lines) |

### Server, CLI, Web API

| File | Purpose |
|------|---------|
| `server.py` | Start of the MCP server (stdio, streamable HTTP, SSE) |
| `cli/` | The command line. `__init__.py` answers at once what needs no tools; `api.py` loads the tools and builds the parser of one command, and runs the shell; `help.py` has the examples, which a test runs, and finds commands in plain words |
| `web_api.py` | Web API entry point |
| `web_api_runtime.py` | FastAPI app creation, CORS, uvicorn |
| `web_api_errors.py` | The one mapping from failures and exceptions to HTTP answers, for all routes |
| `web_api_tools.py` | Tool catalog and invoke route: argument checks, confirm gate, what a live order answers |
| `web_api_handlers.py` | REST route handlers |
| `web_api_geometry.py` | Chart routes: price levels as their tools list them, positions and orders |
| `radar.py` | Watchlist radar compose |
| `web_api_radar.py` | Watchlist routes: radar, session strip, news |
| `web_api_models.py` | Request/response Pydantic models |

### Infrastructure

| File | Purpose |
|------|---------|
| `_mcp_instance.py` | Singleton MCP server instance |
| `_mcp_server.py` | The server class: hands a tool the arguments that the client sent, refuses unknown names, and starts no call that was cancelled before it began |
| `_mcp_http.py` | The server over HTTP: addresses, token, accepted hosts, idle sessions |
| `_mcp_tools.py` | Tool registration decorator, type coercion, `shape_public_tool_output` for all transports |
| `output_profiles.py` | What the short and the full answer of each tool leave out or move to `meta` |
| `detail_levels.py` | Which levels of `detail` each tool has, and what they add. The others mean compact |
| `output_serialization.py` | Turns answers into plain JSON values, once for CLI, MCP and Web API |
| `../utils/minimal_output.py` | The same answer as text, with the same fields |
| `../bootstrap/settings.py` | Reads the settings file and the connection settings at the start, and the limits for orders again before each order if the file has changed |
| `../shared/trade_limits.py` | The user's limits for orders and their magic number, as one pydantic-settings model |
| `../shared/constants.py` | SERVICE_NAME, TIMEFRAME_MAP, TIMEFRAME_SECONDS |
| `../shared/schema.py` | Shared Pydantic schemas |
| `schema_attach.py` | Schema attachment helpers |
| `param_help.py` | What parameters mean, for all transports, and the forms that only the command line has |
| `tool_search.py` | Finds tools by category, or with a question in plain words. `_ALSO_SAID` has what traders say and the texts of a tool do not |
| `tool_texts.py` | Published texts: `--as-of` becomes `as_of`, also in the advice of answers, but never in their data; the reverse for help pages; summaries of docstrings, at most 400 characters |
| `../shared/error_envelope.py` | Standardized error response format |
| `../shared/execution_logging.py` | Execution/query logging |
| `../shared/output_contract.py` | Transport-independent output detail and pagination |
| `../shared/runtime_metadata.py` | Source provenance and runtime timezone metadata |
| `../shared/request_context.py` | The identifier of a request, how long it has waited, and whether its client still waits for the answer |
| `../shared/symbol_catalog.py` | Pure symbol classification, matching, and ranking |
| `../shared/market_sessions.py` | Hours, holidays, and half days of the stock exchanges, from `exchange_calendars` |
| `../analytics/requests.py` | Validated analytics inputs |
| `unified_params.py` | Options that every command has: how to write the answer |
| `patterns_requests.py` | Pattern request models |
| `patterns_settings.py` | Reads the settings of all pattern modes before anything is loaded, and refuses unknown ones |
| `patterns_use_cases.py` | Pattern detection: loads the bars, runs the modes, builds the one answer of all modes |
| `patterns_rows.py` | The rows of all pattern modes: their columns, their order, and which breaks are still news |
| `patterns_engines.py` | The engines for chart patterns: the own one, stock-pattern, and what several of them agree on |
| `data/requests.py` | Data request models |
| `data/use_cases.py` | Data fetch orchestration |
| `data/wait_events/` | Waits: `loop.py` looks and answers, `account.py` follows orders and positions, `market.py` watches prices in the ticks that `ticks.py` keeps, `boundary.py` reads the finished candle |
| `mt5_gateway.py` | MT5 access for tools: connection check, and every function and constant of the package |

## CONVENTIONS

- **Domain pattern**: `{domain}.py` or `{domain}/` (tools) → `{domain}/requests.py` or `{domain}_requests.py` (input models) → `{domain}/use_cases.py` or `{domain}_use_cases.py` (orchestration).
- **`__init__.py` is intentionally minimal** — import modules directly to avoid circular deps.
- **`_` prefix** on `_mcp_instance.py` and `_mcp_tools.py` signals internal infrastructure.
- **Texts are read by assistants**: the first sentences of a docstring, up to 400 characters, describe a tool to MCP
  clients. Say what it does, what it returns, and whether it only previews. The text of a parameter stands in the request
  model, or in `param_help.py` if there is no model or it says nothing. It is published whole, and may have 400 characters at most. `scripts/schema_evaluate.py`
  refuses longer ones, shell forms, and values that the tool does not accept.
- **Trading commands start without the libraries for analysis** (SciPy, statsmodels, the loader of candles), so that no
  order waits for them, and positions can be closed if one is broken. Import those where they are used.
- **Error codes decide the exit status of a command**: 2 if the request is wrong and would fail again, 1 for anything
  else, by the rule in `../shared/error_envelope.py`. The Web API answers 422 by the same rule. A test asks about each new
  code that sounds like a wrong request. A wrong name or value is `invalid_input` everywhere. The words of the loader and
  of the check of periods name their own codes (`_CODE_OF_TEXT` there), so pass them on instead of translating them.
- **A new tool** needs a category in `../shared/tool_categories.py`, a line in `detail_levels.py` if it takes `detail`,
  and a place in `../shared/tool_policy.py` if it changes anything, or if it has to
  answer while analyses occupy all threads. A test asks every published level whether it changes the answer.
- **MetaTrader's package stops the whole process** while it waits: the event loop, all other threads, and all time
  limits. Tests of what happens meanwhile let the made-up terminal wait with `ctypes.PyDLL("kernel32").Sleep`, which does
  the same. `time.sleep` and events let others run, so such tests pass although the real case fails.

## ANTI-PATTERNS

- **Never** import from `core/__init__.py`. Always `from mtdata.core.data import ...`.
- **Never** add business logic here — delegate to `analytics/`, `forecast/`, `services/`, `utils/`, `patterns/`.
- **Never** bypass `shared/error_envelope.py` for error responses in tool functions.
