# tests/ — Test Suite

~650 `test_*.py` files, hybrid pytest/unittest.TestCase. GitHub Actions runs `python -m pytest tests` on Windows (plus a separate foundation-smoke job). No pytest.ini — all config in `conftest.py`.

## NAMING CONVENTIONS

Files mirror `src/mtdata/` module structure with suffix indicating scope:

| Suffix | Scope | Max Lines | Example |
|--------|-------|-----------|---------|
| `_pure` | Unit tests for pure functions, no mocks | 500 | `test_indicators_pure.py` |
| `_business_logic` | Logic tests, may mock external deps | 800 | `test_core_forecast_business_logic.py` |
| `_coverage` | Comprehensive coverage of a module | 1,000 | `test_cli_coverage.py` |
| `_extended` | Integration/extended scenarios | 600 | `test_preprocessing_extended.py` |
| _(no suffix)_ | General tests | 500 | `test_data_service.py` |

### Size Guidelines

- Files larger than their suffix limit should be split into subdirectories:
  - `tests/core/cli/` - CLI tests (formerly `test_cli_coverage.py`)
  - `tests/patterns/coverage/` - Pattern coverage tests (formerly `test_patterns_core_coverage.py`)
  - `tests/trading/coverage/` - Trading coverage tests (formerly `test_trading_coverage.py`)
  - `tests/services/wait_event/` - Wait event tests (formerly `test_wait_event_use_cases.py`)

### Test Domains

| Prefix | Covers | File Count |
|--------|--------|------------|
| `test_trading_*` | Trading logic | 20+ |
| `test_forecast_*` | Forecast engine | 15 |
| `test_report_*` | Report generation | 5 |
| `test_data_*` | Data service | 2 |
| `test_patterns_*` | Pattern detection | 9, and more in `tests/patterns/` |
| `test_volatility_*` | Volatility | 5, and `tests/forecast/volatility/` |
| `test_indicators_*` | Indicators | 3 |
| `denoise/` | Denoising | 5 |
| `test_web_api_*` | Web API | 3 |
| `test_cli_*` | CLI | 6+ (`tests/core/cli/`) |
| `test_server_*` | MCP server | 2 |

## SUBDIRECTORIES

Large modules use subdirectories for organization:

| Directory | Contains | Original File |
|-----------|----------|---------------|
| `tests/core/cli/` | The command line. `_program.py` runs the whole program in this process, from its entry point on, also with a batch from stdin | `test_cli_coverage.py` (6,006 lines) |
| `tests/core/web_api/` | Routes of the Web API that call the real tools on a made-up broker (`_broker.py`). `test_page_answers.py` keeps their answers in `webui/src/test/answers.json` for the tests of the page: if one gets other fields, it writes the file anew and fails once | made-up rows in `test_web_api_geometry.py` and others |
| `tests/core/regime/` | `regime_detect` on markets whose volatility is known for every bar (`_market.py`). `market.ask("hmm", ...)` is a request, `market.until(bar)` the same market at an earlier time | `test_regime_core_coverage.py` (1,594 lines) and twelve more |
| `tests/core/market_scan/` | `market_scan`, `symbols_top_markets` and `market_radar` on the made-up market of the candle tests (`_market.py`), with prices, quotes and spreads that a test sets | `test_symbols_market_scan_coverage.py` (2,866 lines) and `test_market_scan_completeness.py` |
| `tests/core/series/` | Tools for the statistics of a series on markets with known effects. In `_market.py`, `trade(...)` gives a symbol a random walk, and a test adds a drift, a larger size or a wider spread at some time of the day. Checks that effects are found, and that none are invented | `tests/utils/test_temporal_pure.py` (1,414 lines), `test_labels_coverage.py` (1,056 lines) and nine more |
| `tests/core/relations/` | Correlations, leads, links and cointegration on markets whose relations are known. In `_market.py`, `draw(...)` gives symbols their moves at the trading hours of another one. `test_false_finds.py` calls each tool 50 times on unrelated markets and counts what it finds | `tests/forecast/test_causal_extended.py` (1,875 lines) and eight more |
| `tests/core/mcp_server/` | What an MCP client sends and gets. `_client.py` is a client in this process, connected to the server with all tools | |
| `tests/patterns/coverage/` | 2 focused files on the engine stock-pattern | `test_patterns_core_coverage.py` (2,461 lines) |
| `tests/patterns/` | Pattern tests by detector; `_bars.py` draws bars through given turning points, `_market.py` is a terminal with a made-up market whose hours, holes and late bars the tests choose | `test_patterns_business_logic.py` (3,736 lines) |
| `tests/trading/coverage/` | 5 focused trading test files | `test_trading_coverage.py` (2,837 lines) |
| `tests/trading/ideas/` | `trade_idea_compose` with all its real tools on the made-up broker. `add_bars` in `_market.py` draws bars of a known volatility | `test_trade_idea_compose.py` and two more, which fed it made-up answers of these tools |
| `tests/services/wait_event/` | Waits through the public tool on a made-up broker (`_broker.py`) behind the real adapter. Tests script its quotes (`tape`, `path`) and what happens to orders and positions (`order`, `fill`, `finish`, `trade`, `position`, `close`, `close_by`). As at a real broker, a market order is listed for a moment (`carries_out`) before it is a deal. News can arrive late (`delay`), reads can fail (`fail`), and the PC clock can be wrong | `test_wait_event_use_cases.py` (2,744 lines) |
| `tests/services/ticks/` | `data_fetch_ticks` on the same broker: how much the terminal has to read, pages that add up, and what the answers say | parts of `tests/services/coverage/test_fetch_ticks.py` |
| `tests/services/finviz/` | Finviz tools on a stand-in site (`_site.py`) below the `finvizfinance` library, so that its parsers run too | `test_finviz_service_hardening.py` and parts of `test_finviz.py` |
| `tests/services/news/` | Ranked news on made-up providers with a fixed clock (`_feed.py`), labelled headlines (`_labelled.py`) and built `news.dat` files (`_file.py`) | `test_unified_news_business_logic.py` and `test_news_observations.py` |
| `tests/services/candles/` | Candle requests through the public tool on a made-up market with weekends, nights, pauses and a moving clock (`_market.py`). `market.ask(...)` is a request, `market.reads` what the terminal had to load | new; checks properties, such as "the pages add up to the period" |
| `tests/services/coverage/` | 6 focused data-service test files | `test_data_service_coverage.py` (2,992 lines) |
| `tests/utils/denoise/` | The filters. `test_properties.py` asks every filter for the same properties: a constant and a straight line stay, units do not matter, causal ones know no later bars. `test_filters.py` compares single ones with definitions and libraries | `test_denoise_*.py` in `tests/utils/` |
| `tests/forecast/barriers/` | Focused barrier test files on made-up prices. The `market` fixture sets the bars, the quote, and the usual commission that every barrier tool sees | `test_forecast_barriers.py` (2,723 lines) |
| `tests/forecast/volatility/` | 12 focused volatility test files on simulated markets of known volatility | `test_volatility_coverage.py` (2,643 lines) |
| `tests/forecast/methods/` | What single methods answer through the public forecast on made-up bars (`_bars.py`). `ask` gives the answer and `forecast` the path. `test_every_method.py` runs all of them on the same histories | |
| `tests/forecast/backtests/` | 9 focused forecast backtest files on made-up markets (`_market.py`) | `test_backtest_extended.py` and seven more |
| `tests/forecast/training/` | Training jobs and stored models, with a made-up method that real workers know (`_made_up.py`) and a second program (`_program.py`) | `test_task_manager.py`, `test_engine_integration.py` and more |
| `tests/forecast/tuning/` | 6 focused files on the search for better settings, with a method whose best setting is known (`_growth.py`). For the time limit, a made-up clock moves on with each forecast | `test_tune_business_logic.py` and two more |
| `tests/options/` | Option chains, prices and calibration. `_providers.py` stands in for Yahoo and Tradier below `requests`, and `_formulas.py` holds closed formulas to compare QuantLib with | `test_options_service.py` (1,458 lines), `test_quantlib_tools.py` and seven more |
| `tests/levels/` | Tests of pivots, support/resistance, confluence and volume profiles on a made-up terminal behind the real loader (`_terminal.py`) | `test_support_resistance_pure.py`, `test_confluence_levels_tool.py` and four more |
| `tests/analytics/execution/` | `trade_execution_quality` on the made-up broker of the trading tests, with quotes and fills at given seconds (`_desk.py`) | `test_execution_observations.py` and parts of `tests/core/test_analytics_business_logic.py` |
| `tests/analytics/strategies/` | 9 focused strategy test files on a made-up broker (`_broker.py`) that serves bars, quotes and deals | `test_strategy_backtest_business_logic.py` and six more |
| `tests/docs/` | Guides and prompts against the program. `test_forecast_guides.py` runs every `forecast_generate` that the guides show, and `test_tuning_guide.py` every command of the tuning guide. `test_prompts.py` runs every call in `prompts/` on the made-up broker and looks up every option and field that they name. `test_upgrading.py` checks each row of `UPGRADING.md`: names in its columns Gone and Before must not work any more, all others must. If one of them fails after a change of a tool, correct the text | |

## CONFTEST FIXTURES

`conftest.py` (278 lines) handles critical test infrastructure:

- **`sys.modules` stubbing**: Injects `MagicMock` for `MetaTrader5` into `sys.modules` at import time so tests run without a real MT5 terminal.
- **`mt5_module` fixture**: Per-test MT5 stub with automatic cleanup.
- **No data providers**: A request to Finviz, Yahoo or Tradier raises. Tests of the Finviz tools use the `site` fixture of `tests/services/finviz/`, whose stand-in site serves small pages below the library. Tests of the options tools use the `market` fixture of `tests/options/`.
- **`_mt5_stub`**: A test file that needs its own stand-in for MT5 gives it this name at module level, and every test of the file starts with it. Never assign `sys.modules["MetaTrader5"]` while a file is imported: that changes the results of all other tests in the same run.
- **`pytest_runtest_setup/teardown` hooks**: Install the stand-in, take away what earlier tests left on the MT5 adapter, and clear scipy's `_issubclass_fast` LRU cache between tests to prevent pollution from fake `torch` module injection.
- **Private files**: Points the settings for the order keys, forecast jobs, stored models, caches and the shared lock at a temporary folder, so that tests never open the files of a real installation.
- **Path setup**: Adds `src/` and project root to `sys.path`.

## MOCKING PATTERNS

- **MT5 interactions**: Always use `unittest.mock.patch`, the `mt5_module` fixture, or a `_mt5_stub`. Never call real MT5 API in tests.
- **All tools on one terminal**: `tests/core/_terminal.py` is a made-up MetaTrader 5 with prices, positions, orders and past trades that every tool can work on. `tests/core/test_answer_forms.py` calls the tools there and compares JSON with the texts of CLI and MCP. A new tool needs a line in its `CALLS`. `tests/core/test_loader_warnings.py` runs the same calls and checks that a warning of the history loader reaches each answer.
- **Made-up terminal**: For everything that depends on time (broker clock, wrong PC clock, closed markets, hidden symbols, missing bars, new deals), use `Terminal` from `tests/_terminal.py`. It keeps broker time and stands in for the MetaTrader5 package itself, so the real adapter and gateway run. Tests give all times in UTC and move the clock instead of waiting. Set `answers = False` to test a process that has not connected yet, such as a single command. `test_made_up_terminal.py` holds the odd answers that it shares with the real one.
- **Made-up broker**: For everything that sends orders, use the `broker` fixture of `tests/trading/conftest.py` (`_broker.py`). It behaves like the demo account of a real broker with hedging: `test_made_up_broker.py` holds what was seen there, and `_refusals.py` what it refuses and which margin it asks for. Netting accounts follow MetaTrader's help, because nobody could try one.
  - The market: `quote` sets the prices. `fill`, `trigger`, `hit_stop` and `hit_target` move them to an order or a level. With `takes=0.3` the broker needs that long, and until then it refuses every change of the ticket. Orders expire when their time has passed (`wait`).
  - Other programs: `before_send` acts right before a request and `on_send` right after it, for example with `broker.execute(...)` or `broker.later(0.1, ...)`. Both act for each request; `meanwhile(...)` acts once, right before the next one.
  - Trouble: it can lose replies (`replies`, `lose_reply`), refuse by a rule (`refuses`), have a closed market (`market_open`), forget levels (`takes_levels`), or show them (`levels_lag`) or everything (`lag`) late. Requests take no time unless `takes_time` is set. Then a stop or a fill that was planned with `later` can overtake them.
  - The tools: `place`, `preview`, `modify`, `close`, `history`, `journal` and `session` call the public ones. `place` asks for full detail; `test_live_answers.py` holds what the short answer shows. `traded` adds a position of the past, and `booked` a deposit or a commission. The fixture `limits(MAX_VOLUME="0.05")` sets limits for one test, as the environment does.
  - The risk of open positions: `add_prices` in `_prices.py` draws past bars for markets with hours of their own, and `value_at_risk` asks the tool.
  - Check what was sent, what is open afterwards, and what the answer says. `test_every_reply.py` sends each kind of order into each kind of reply: a new kind of either belongs in its table.
- **MetaTrader's numbers**: Hand-made gateways inherit from `MT5Constants` in the same file, which reads the constants from the installed package. Do not write them down by hand.
- **torch/GPU**: Some `_coverage` tests inject a fake `torch` module — conftest clears scipy cache to prevent cross-test leaks.
- **Style**: Both `def test_*()` (pytest-style) and `class TestX(unittest.TestCase)` coexist. New tests can use either.

## ANTI-PATTERNS

- **Never** run tests against a live MT5 account — always mock.
- **Never** delete failing tests to "pass" — fix the underlying issue.
- **Never** import `conftest.py` directly — pytest discovers it automatically.
- **Never** let coverage files grow beyond 1,000 lines — split into subdirectories when they approach the limit.

## CLEANUP HISTORY

2026-06-15: Phase 4 test reorganization
- Split `test_forecast_barriers.py` (2,723 lines) into 8 focused files in `tests/forecast/barriers/`
  - `test_hit_probabilities.py` (318 lines): hit probabilities, closed form, GBM/HMM/bootstrap/GARCH
  - `test_optimize_basic.py` (292 lines): optimize signature, optuna, fast_defaults, bool flags
  - `test_optimize_profiles_ensemble.py` (339 lines): search profiles, ensemble, live price, geometry
  - `test_optimize_output_grid.py` (456 lines): output modes, grids, constraints, tie probs, trade gate
  - `test_optimize_guardrails.py` (382 lines): input validation, EV warnings, guardrails
  - `test_trading_costs.py` (483 lines): spread/commission/slippage, cost-adjusted metrics
  - `test_statistical_quality.py` (383 lines): statistical significance, error handling, ensemble degradation
  - `test_candidate_eval.py` (159 lines): candidate viability, unresolved PnL, barrier geometry
- All 110 tests preserved with identical assertions
- Renamed 4 files to match `_business_logic` convention
- Deleted 3 duplicate files (cli, data_service, trading business_logic)
- Split 4 large files into 19 focused subfiles in 5 subdirectories
- Total: 235 test files (was 213), +22 files but much better organization

2026-06-15: Phase 5 test reorganization
- Split `test_data_service_coverage.py` (2,992 lines) into 7 focused files in `tests/services/coverage/`
  - `_helpers.py` (141 lines): shared imports, fixture builders, patch-target constants
  - `test_internals.py` (670 lines): helper tests, TestShiftRateTimes, TestFetchRatesWithWarmup, TestBuildRatesDf, TestTrimDfToTarget
  - `test_fetch_candles_core.py` (846 lines): success paths, error paths, datetime queries, forming-candle and quality-filter behaviour
  - `test_fetch_candles_indicators.py` (497 lines): indicator specs and display names
  - `test_fetch_candles_advanced.py` (160 lines): denoise features. Simplified answers are in `candles/test_simplified.py` and `ticks/test_sketches.py`
  - `test_fetch_ticks.py` (667 lines): all fetch_ticks tests including volume stats
  - `test_edge_cases.py` (237 lines): edge cases from TestEdgeCases
- 157 tests preserved with identical assertions; 2 pre-existing failures carried forward unchanged
- Total: 242 test files (+7 new, 1 removed = net +6)

2026-08-12: Satellite fold (no coverage cut)
- Deleted `test_forecast_helpers_coverage.py` (strict subset of `test_forecast_common_coverage.py` / `test_forecast_common_business_logic.py`)
- Folded leftover satellite files into domain homes (wait-event, wait-candle, market_status, ticker, job_store, minimal_output, finviz symbols, CLI help/list/typed-args, remaining_logic_fixes, volume_validation_fix)
- Kept every unique assertion; dropped only literal duplicates (select-simplify ticks, selectkbest wrapper without y)
- Total: 269 test files (was 285)
