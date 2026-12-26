# services/ — Data Access Layer

Thin service layer for external data sources. No business logic — data retrieval only. Python modules including the `data_service/`, `finviz/`, and `research/` packages.

## FILE MAP

| File | Lines | Purpose |
|------|-------|---------|
| `data_service/` | package | **MT5 history gateway**: candles, ticks. `__init__.py` re-exports the public API; `query.py` (datetime/calendar bounds, `query_applied`), `errors.py` (no-data/weekend/last-error), `candles.py` (`fetch_candles` with warmup, denoise and indicators; `fetch_history_frame` for analyses, which also takes stock splits out; `history_with_warmup` for tests, and `note_late_start` if they begin before the broker's first bar; all read through `_fetch_rates_with_warmup`, which waits for missing bars, finds the first bar of a period, and loads at most `MAX_HISTORY_BARS` at once), `ticks.py` (`newest_ticks`, `first_ticks` and `read_ticks` read numpy arrays and stop in time; `fetch_ticks` for the tool, `fetch_tick_frame` for analyses). `core/data/` stays the MCP/wait-event layer. |
| `finviz/` | package | Finviz web scraping: fundamentals, screening, news, economic calendar |
| `research/` | package | Shared research errors/payloads; registry used by multi-source news |
| `options_service.py` | — | Option chains from Yahoo and Tradier in one form, with contract terms, expiry times and errors. It always loads a whole expiration |
| `news_service.py` | — | Finds and reads the terminal's `news.dat` |
| `unified_news.py` | — | Unified news provider orchestration |
| `news_markets.py` | — | What a symbol stands for: one table of currencies, indices, commodities and coins with their words and names elsewhere |
| `news_words.py` | — | Word lists: whether a headline is about an instrument, and how much it matters |
| `news_embeddings.py` | — | Optional news embedding/reranking backend |
| `news_text.py` | — | Text repair, and whether a headline names a company |
| `__init__.py` | — | Empty |

## CONVENTIONS

- Services are consumed by `core/` tool modules (`core/data/`, `core/finviz/`, etc.) — never called directly by end users.
- `data_service/` handles MT5 connection init, credential loading from `.env`, and all MetaTrader5 history API calls.
- `finviz/` uses the `finvizfinance` library for web scraping — no API key required. Only `finviz/pages.py` loads pages: one function per page, which raises when the page is not the expected one.

## ANTI-PATTERNS

- **Never** add business logic (forecasting, pattern detection, etc.) to service files — they are pure data access.
- **Never** hand out texts of others, such as headlines, without `utils/security.py`, which drops what nobody can see.
- **Never** call MT5 API functions outside `data_service/` or `utils/mt5.py` — centralize connection management.
- `data_service/` is the MT5 history gateway — when modifying, ensure MT5 connection guards are preserved.
