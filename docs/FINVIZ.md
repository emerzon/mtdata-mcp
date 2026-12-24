# Company and calendar context

**Audience:** User

Look up **US company facts**, stock screens, insider filings, and a delayed
forex/crypto/futures snapshot — plus a filterable **economic and earnings
calendar** — without leaving mtdata.

These commands currently use [Finviz](https://finviz.com) as the research
adapter. They **complement** MetaTrader 5; they do not replace the terminal
for live quotes. The provider states a nominal 15–20 minute delay; Finviz
does not stamp an observation time, so that range is not a measured age.
Treat it as background, not a live tape.

Everyday headlines still start at [NEWS.md](NEWS.md) (`news`). This page is
the table-and-dossier side: `equity_profile`, `screener`, `calendar`,
`asset_performance`, and the raw `news` provider pages.

**Dense terms:** [Finviz](GLOSSARY.md#finviz)

**Related:** [News](NEWS.md) · [CLI](CLI.md) · [Glossary](GLOSSARY.md) · [Setup](SETUP.md)

---

## Quick start (read-only)

```bash
# Company summary (P/E, EPS, market cap, …)
mtdata-cli equity_profile AAPL --json

# Ranked news for a ticker (preferred everyday path)
mtdata-cli news AAPL --json

# Screen US stocks
mtdata-cli screener --filters '{"Sector": "Technology", "P/E": "Under 15"}' --json

# High-impact economic calendar
mtdata-cli calendar --kind economic --impact high --json

# Delayed forex performance snapshot — not a live quote
mtdata-cli asset_performance --universe forex --json
```

In the Web UI, open **Tools** and search the same command names. From an
assistant: “Run `equity_profile` for AAPL. Do not trade.”

Company tools take US tickers such as `AAPL`. MetaTrader 5 symbols may
be suffixed (`AAPL.NAS`). Suffixes of US exchanges are accepted and reported as
`requested_symbol` plus `finviz_ticker`. A share listed elsewhere, such as
`TSCO.L` in London, is refused: in the US the same letters can stand for
another company. Several broker contracts can match
one ticker, so the reverse mapping is not guessed. If a MetaTrader 5 tool
rejects the bare ticker, use its `details.did_you_mean` list or
`symbols_list --search AAPL`.

---

## Which command?

| You want | Command |
|----------|---------|
| Ranked headlines + a few upcoming events | `news` — see [NEWS.md](NEWS.md) |
| One stock’s raw provider news page | `news NVDA --view ticker --source finviz` |
| Broad headlines or blogs | `news --view market --source finviz` |
| Filterable event table | `calendar` |
| This week’s earnings list | `calendar --kind earnings --view period` |
| Company summary / description / ratings / peers / insider | `equity_profile --sections …` |
| Screen US stocks or list valid filters | `screener` |
| Delayed forex, crypto, futures, or market-wide insider table | `asset_performance --universe …` |
| Live broker quote | `market_ticker` / `symbols_top_markets` — not these tools |

Pin an adapter with `--source finviz` when you want that provider only.
`equity_profile` and `screener` advertise only `auto` and `finviz`.
`--source mt5` remains on the schema for `calendar` and `asset_performance`,
but those jobs have no MetaTrader 5 table yet — the response is
`research_capability_unsupported`, not an empty fake table.
`news --source mt5` does work for the broker news feed.

Booleans on the CLI are `true` / `false`.

---

## `equity_profile`

A US-issuer dossier. Default compact output is a **fundamentals summary**.

```bash
mtdata-cli equity_profile AAPL --json
mtdata-cli equity_profile AAPL --sections valuation --detail full --json
mtdata-cli equity_profile AAPL --sections all --json
mtdata-cli equity_profile AAPL --sections all --detail full --json
mtdata-cli equity_profile TSLA --sections description --json
mtdata-cli equity_profile MSFT --sections peers --json
mtdata-cli equity_profile GOOGL --sections ratings --json
mtdata-cli equity_profile AAPL --sections insider --limit 10 --json
mtdata-cli equity_profile AAPL --sections summary,description,ratings --json
mtdata-cli equity_profile AAPL --sections valuation,ownership --json
```

| Flag | Default | What it does |
|------|---------|----------------|
| `--sections` | `summary` | Comma-separated slices. Fundamentals: `summary`, `valuation`, `performance`, `technical`, `dividends`, `ownership`, `profile`, `all`. Extra: `description`, `ratings`, `peers`, `insider`. |
| `--fields` | (none) | Single metrics in place of the summary, such as `pe_ratio,rsi_14`. If none of the names is known, the error lists the valid ones. |
| `--limit` / `--offset` | `5` / `0` | Which rows of `ratings`, `peers`, and `insider` to show. |
| `--source` | `auto` | Adapter pin. |

A flag that would change nothing is refused (`incompatible_parameters`), for
example `--limit` without one of the three row sections.

`--sections` and `--detail` are independent: `sections=all` returns every
metric of the page in compact, too. Several fundamental slices
(`valuation,ownership`) return the fields of all of them.

In JSON, metrics are always at `fundamentals.<field>`, whichever slices you
combine, with their `units` at the root. The rows are at `ratings.items`,
`peers.items`, and `insider.items`, with a `pagination` next to them, and the
business description is at `description.text`. If one slice fails, or Finviz
lists nothing for it, the others are still there, and `section_errors` says why.

Percentage metrics are JSON numbers on the `1.0 = 1%` scale and carry
`units`. Finviz gives next year's earnings per share (EPS) twice: what
analysts expect in dollars is `eps_next_year_estimate`, and the growth over
this year is `eps_next_year_growth_pct`. Dividend amounts come with their
yield, for example `dividend_ttm` and `dividend_ttm_yield_pct`. Dates are
`YYYY-MM-DD`. A cell that mtdata cannot read stays as text under
`raw_<field>`.

`--fields` takes the names from an answer, or Finviz's own labels such as
`P/E`. If some are unknown, the others are returned with
`partial_failure=true` and a list of `missing_fields`.

A price beyond the yearly range that Finviz reports sets `new_52w_high` or
`new_52w_low`. A share split that is not yet worked into the range looks the
same, so a warning reminds you of that.

Price targets of analysts are in US dollars per share.
`price_target_change_pct` compares a target with the firm's previous one.

Insider rows show who traded, in which role, what and when. `insider.summary`
counts all trades that Finviz lists for the company, not only the rows shown,
with the first and last date and the dollar totals of purchases and of sales. A
*proposed sale* is the announcement of one (SEC Form 144), so it is counted
apart.

---

## `screener`

Screen US stocks, or list the filter catalog.

```bash
# Tech on NASDAQ
mtdata-cli screener --filters '{"Exchange": "NASDAQ", "Sector": "Technology"}' --json

# Compact key=value
mtdata-cli screener --filters "exchange=NASDAQ,sector=Technology" --json

# Comparison aliases
mtdata-cli screener --filters "pe_under=15,beta_under=1" --json

# Native Finviz URL tokens
mtdata-cli screener --filters "exch_nasd,sec_technology" --json

# Valuation columns; default order is largest market cap first
mtdata-cli screener --filters '{"Dividend Yield": "Over 5%"}' --view valuation --json

# List filters, then inspect one
mtdata-cli screener --list-filters true --json
mtdata-cli screener --list-filters true --search dividend --json
mtdata-cli screener --list-filters true --filter-name "Market Cap." --json

# The largest gains of the day among companies worth more than 10 billion dollars
mtdata-cli screener --signal "Top Gainers" --filters cap_largeover --order=-change --json

# All names that --order and --signal take
mtdata-cli screener --list-filters true --filter-name order --value-limit 100 --json
mtdata-cli screener --list-filters true --filter-name signal --value-limit 100 --json
```

| Flag | Default | What it does |
|------|---------|----------------|
| `--filters` | (none) | JSON object, `key=value` pairs, or Finviz shorthand. Names are provider-defined. |
| `--signal` | (none) | One of Finviz's ready-made screens, such as `Top Gainers`, `Unusual Volume`, `New High`, `Oversold`, or `Double Bottom`. Filters narrow it down further. |
| `--order` | `-marketcap` | What to sort by: a column of the answer, such as `pe_ratio`, or a name of Finviz. A leading minus puts the largest first: `--order=-dividend_yield`. |
| `--view` | `overview` | Column set: `overview`, `valuation`, `financial`, `ownership`, `performance`, `technical`. |
| `--list-filters` | `false` | List valid filter names instead of screening. |
| `--search` | (none) | Filter-catalog search when `--list-filters true`. Name matches rank ahead of option-value hits. Compact search returns `value_count` plus a small `matched_values` sample. |
| `--filter-name` | (none) | One filter’s accepted values when `--list-filters true`. |
| `--value-limit` / `--value-offset` | `20` / `0` (compact) | Page within one filter's accepted values. Full detail returns all values unless `--value-limit` is supplied. |
| `--limit` / `--page` | `20` / `1` | Result page. Catalog listing uses `--limit` / `--offset`. Nonzero `--offset` in results mode is rejected; use `--page`. |

**Common JSON keys:** `Exchange`, `Index`, `Sector`, `Industry`, `Country`,
`Market Cap.`, `P/E`, `Forward P/E`, `PEG`, `P/S`, `P/B`, `Dividend Yield`,
`EPS growth this year`, `Return on Equity`, `Current Ratio`,
`Analyst Recom.`, `RSI (14)`, `50-Day Simple Moving Average`,
`Average Volume`, `Price`, `Beta`.

Screener percentages are numeric points (`1.0 = 1%`), just as Finviz prints
them. Metrics have the same names as in `equity_profile`. Compact shows the
main columns of the chosen view, `--detail full` all of them.

---

## `calendar`

A **table** of scheduled events. `news` still surfaces a few upcoming/recent
items in ranked buckets; use `calendar` when you need filters and paging.

```bash
mtdata-cli calendar --json
mtdata-cli calendar --kind economic --impact high --currency USD --json
mtdata-cli calendar --kind earnings --start 2026-03-01 --end 2026-03-15 --json
mtdata-cli calendar --kind dividends --json
mtdata-cli calendar --kind earnings --view period --period this-week --json
mtdata-cli calendar --kind earnings --view period --period this-week --include-elapsed true --json
```

| Flag | Default | What it does |
|------|---------|----------------|
| `--kind` | `economic` | `economic`, `earnings`, or `dividends`. |
| `--view` | `range` | `range` is the date-range table. `period` is the compact earnings window and requires `--kind earnings`. |
| `--period` | `this-week` | With `--view period`: `this-week`, `next-week`, `previous-week`, `this-month`. |
| `--impact` | (all) | Economic only: `low`, `medium`, `high`, or comma-separated such as `high,medium`. |
| `--country` / `--currency` | (none) | Economic only, for example `US` / `USD`. Finviz currently covers US releases; a non-US filter can return an empty table even when that region has events. |
| `--start` / `--end` | next 7 days (economic) or 30 days | Inclusive `YYYY-MM-DD`, ISO timestamp, or relative date such as `yesterday`. Dates are days in New York. A timestamp selects economic releases by their time; for earnings and dividends only its day counts, because Finviz gives no more. `--start` alone covers the 7 days after it, a past `--end` alone the 7 days before it. |
| `--upcoming` | live default | Economic only: keep unreleased events. Defaults on when no date range is passed, off for an explicit range. |
| `--include-elapsed` | `false` | Period view: include reports that are out already. `previous-week` is always an archive. |
| `--limit` / `--page` | `20` / `1` | Page size. |

`start` and `end` name the days that were searched, in the zone
`calendar_timezone`; timestamps come back unchanged, and
`start_precision`/`end_precision` say which of the two you gave. The times of
the events themselves are in the zone `timezone`. Successful snapshots
include UTC `data_fetched_at` and `is_realtime=false`. Compact rows keep
canonical scheduled time, event, country/currency, impact, and parsed
actual/forecast/previous values; raw provider text and parse diagnostics
are in `--detail standard` or `--detail full`.

---

## `asset_performance`

Delayed **research tables**. Not an executable quote — use `market_ticker`
or `symbols_top_markets` for the broker price. Responses set
`quote_role=research_context_not_live_broker_quote`.

```bash
mtdata-cli asset_performance --universe forex --json
mtdata-cli asset_performance --universe forex --rank-by day --json
mtdata-cli asset_performance --universe forex --symbol EURUSD --json
mtdata-cli asset_performance --universe crypto --json
mtdata-cli asset_performance --universe futures --json
mtdata-cli asset_performance GOLD --universe futures --json
mtdata-cli asset_performance --universe insider --option "top week buys" --json
```

| Flag | Default | What it does |
|------|---------|----------------|
| `--universe` | `forex` | `forex`, `crypto`, `futures`, or `insider`. |
| `--symbol` | (none) | Optional forex, crypto, or futures filter such as `EURUSD`, `BTC`/`BTCUSD`, or the provider ticker/name. Crypto is USD-quoted; `BTC/EUR` and other non-USD pairs are rejected. |
| `--option` | `latest` | Insider slice: `latest`, `latest buys`, `latest sales`, `top week`, `top week buys`, `top week sales`, `top owner trade`, `top owner buys`, `top owner sales`. |
| `--rank-by` | (none) | Forex, crypto, and futures: rank the table before paging (`5min`, `hour`, `day`, `week`, `month`, `quarter`, `half`, `year`, `ytd`). Rank keys `quarter` and `half` map to output fields `perf_quarter_pct` and `perf_half_year_pct`. Omit to keep `selection_order=provider_table_order`. |
| `--order` | `desc` with `--rank-by` | Rank direction: `desc` or `asc`. Requires `--rank-by`. |
| `--limit` / `--offset` | `20` / `0` | Forex, crypto, and futures paging. Applied after `--rank-by`. |
| `--page` | `1` | Insider paging. |

Metal futures use provider names `GOLD`/`SILVER` or contract tickers such as
`GC`. Spot broker names `XAUUSD`/`XAGUSD` identify different instruments and
return a complete command for requesting futures context explicitly.

Futures are found by ticker (`GC`), by name (`gold`), or by the beginning of
either (`nasdaq`). A currency pair selects the future on that currency: `6E`
for `EURUSD`, `6J` for `USDJPY`. The futures on the yen, the Canadian dollar and
the Swiss franc are quoted in US dollars, the other way round than `USDJPY`,
`USDCAD` and `USDCHF`, so they move in the opposite direction. A warning tells
you when that is the case.

Forex, crypto, and futures rows share one schema: the delayed `price`, and
`perf_*_pct` as percent (`1.0 = 1%`). Quarter and half-year horizons are
`perf_quarter_pct` and `perf_half_year_pct`. Check `units` and
`performance_format`. Futures rows do not say which contract they stand for,
and rate futures such as `10Y` show a yield as their price.

---

## `news` provider pages

Preferred everyday path: `mtdata-cli news SYMBOL` (ranked, mixed sources).
Raw Finviz pages:

```bash
mtdata-cli news NVDA --view ticker --source finviz --limit 10 --json
mtdata-cli news --view market --source finviz --news-type news --json
mtdata-cli news --view market --source finviz --news-type blogs --json
```

`--view ticker` needs a symbol. Not every headline on a company's page is about
that company, so `relevance_basis` says why it is there: it has the company's
name (`headline_company_name`), a well-known brand such as Google for Alphabet
(`headline_brand_name`) or its ticker (`headline_symbol_token`), or Finviz only
lists it there. `--page` is the provider page for ticker and market views.
Full contract: [NEWS.md](NEWS.md).

---

## Deeper detail

### Delay and throttling

Finviz prices are 15 to 20 minutes old by its own account
(`nominal_provider_delay_minutes`). It never says when a price was observed;
`data_fetched_at` is only the time of the download. For US shares the answer
therefore also has the `market_state` of the New York Stock Exchange: `open`,
`pre_market`, `after_hours`, or `closed`. Unless it is `open`, a price can be
that of the last regular close, whose time is `latest_completed_session`, and a
warning says so.

Finviz limits how often it can be asked. mtdata therefore loads a page only
once for all sections of a company. A running server or `mtdata-cli shell` also
keeps what it has read for a minute: the same question costs nothing, and
`data_fetched_at` still says when the page was downloaded. If Finviz wants a
pause, the answer is `error_code=finviz_rate_limited` with
`retry_after_seconds`, and the server does not ask Finviz again before that time
is over. A single CLI command remembers nothing, so please wait yourself.

### Company percentages and fields

Growth is always per year. `*_cagr_pct` is the average over the past three or
five years (compound annual growth rate), and `eps_next_5y_growth_pct` what
analysts expect for the next five. `ttm` stands for the last twelve months.
`eps_qoq_growth_pct` and `sales_qoq_growth_pct` compare the last quarter with
the same quarter a year before.

### Screener filter formats

- JSON uses exact Finviz names: `{"Exchange":"NASDAQ"}`.
- Key-value pairs use compact keys: `country=USA,marketcap=mega`.
- Comparison aliases such as `pe_under=15` map to Finviz “Under/Over” options.
- Native shorthand uses Finviz URL tokens such as `cap_largeover,exch_nyse`.
  Invalid tokens are listed in the error details.

### Long calendar ranges

Finviz sends economic releases one calendar week at a time. mtdata stops as
soon as your page is full, so a short page of a long range is quick. It then
knows only that there are more releases: `pagination.total` is null, and
`total_lower_bound` counts those found so far. One request covers at most a
year. Earnings and dividends have an exact total, and at most 500 rows per page;
if Finviz sends fewer rows than it announced, the answer says so with
`partial=true` and a warning.

### Calendar rows

Economic rows use provider fields `date`, `event`, `ticker`, `importance`
(`1` low, `2` medium, `3` high), `actual`, `forecast`, `previous`,
`category`, `reference`, and `referenceDate` when present. The tool exposes
`symbol` for `ticker` and `reference_date` for `referenceDate`. Raw
`actual` / `previous` / `forecast` strings are kept; parseable prints also
expose `actual_value`, `previous_value`, `forecast_value`, plus shared
`unit` / `scale` when those fields agree (`percent` with `1.0 = 1%`,
`currency` with a `$`/`€`/`£`/`¥` marker and ISO code, or `count` with a
K/M/B/T multiplier and no currency symbol). Events are
unique by `calendar_id` before pagination. Rows without an ID use a composite
of scheduled time, event, symbol, category, reference, country, and currency.
If Finviz lists a release twice with different values, the field in question is
`null` (compact leaves it out), `provider_conflicts` has both values, and a
warning points to it.

Economic `event_time_precision` follows the provider token, not the converted
UTC clock. A real New York timestamp such as `19:00` in winter remains
`exact` even though it converts to `00:00Z` on the next UTC date. An explicit
date-only token remains `date_only` and keeps its provider calendar date.

Finviz names no country, and its calendar covers US releases. So every release
counts as a US one (`country_attribution=provider_coverage`), unless its ticker
begins like that of another region (`inferred`). `--currency EUR` is therefore
usually empty, with a warning: this does not mean that nothing is due there.

Earnings rows distinguish exact times from session buckets. Provider `08:30`
and `16:30` New York markers become a calendar date with
`earnings_timing=before_market` or `after_market` and
`event_time_precision=session_bucket`. `is_earning_date_estimate` qualifies
the date.

The period view lists companies in the order of their reports, with price and
volume. On a weekend, `this-week` can already be the coming one: `period_start`
and `period_end` say which days Finviz means.

Finviz gives the day of a report and whether it comes before the open or after
the close, but no time. So reports before the open (or without either mark)
leave the list of the current week at 09:30 New York, and reports after the
close at 20:00. From 16:00 on, the latter carry
`report_status="may already have reported"`. `pagination.total` counts the
reports still to come, `reports_in_period` all of them. Rows with a day outside
the period are left out with a warning (`period_rows_rejected`, `partial`).

Earnings EPS families stay unlabeled (`eps_basis=provider_unspecified` and
`eps_reported_basis=provider_unspecified`) because Finviz does not name the
accounting basis. Estimate/actual/surprise triples stay together in compact
output. A warning is added when the two surprise signs disagree. Monetary
earnings and dividend amounts do not invent a listing currency: the payload
sets `currency_status=unavailable` instead of `currency_basis=listing_currency`.

Dividends: if a requested range starts before the current New York date but
extends into the future, mtdata retries the current-forward portion. The
response reports effective `start`, keeps `requested_start`, and sets
`partial=true` and `range_complete=false`.

Pagination is the shared offset-based object in
[OUTPUT.md](OUTPUT.md#pagination), even when you pass one-based `--page`.

### Insider market-wide order

`universe=insider` `latest*` feeds keep provider filing-recency order
(`ordering=filed_at_descending`). Compact rows split `transaction_date` from
timezone-qualified `filed_at`. A Form 144 proposed sale is a filing, not a
completed sale, and is not added to executed-sales totals.

### Crypto rounded prices

Finviz may round very low token prices to zero. In that case the row uses
`price_status: unavailable_provider_rounded_zero`, omits `price`, and adds a
warning instead of presenting zero as tradable. After a `--symbol` filter,
warnings that only name coins not in the returned rows are dropped.

---

## See also

- [NEWS.md](NEWS.md) — Ranked headlines (preferred everyday feed)
- [CLI.md](CLI.md) — Command usage
- [MARKET.md](MARKET.md) — Live broker quotes and scans
- [GLOSSARY.md](GLOSSARY.md)
- [SAMPLE-TRADE.md](SAMPLE-TRADE.md)

