# Options and QuantLib

**Audience:** User

Look up **US stock option chains** (lists of puts and calls) and, separately, **price a barrier-style option on your machine**.

A chain is “what strikes and expiries exist.” Local pricing is a calculator: you type spot, strike, barrier, and volatility. You do not need MetaTrader 5 for the calculator. For *FX take-profit / stop-loss odds* on MetaTrader 5 paths, use [BARRIER_FUNCTIONS.md](BARRIER_FUNCTIONS.md) instead — related idea, different tool.

For *MT5 path* TP/SL hit probabilities on underlyings, see [BARRIER_FUNCTIONS.md](BARRIER_FUNCTIONS.md) — related idea, different stack.

**Dense terms:** [QuantLib](GLOSSARY.md#quantlib) · [Heston](GLOSSARY.md#heston-model) · [Barrier option](GLOSSARY.md#barrier-option) · [Implied vol](GLOSSARY.md#volatility)

**Related:** [Barriers (MT5)](BARRIER_FUNCTIONS.md) · [Finviz](FINVIZ.md) · [CLI](CLI.md) · [Glossary](GLOSSARY.md)

---

> **Dependencies:** Options chain data uses anonymous Yahoo cookie/crumb negotiation by default and may still fail with 401/429 responses. When `MTDATA_OPTIONS_PROVIDER=tradier` or `auto`, mtdata retries Yahoo if Tradier is unavailable or misconfigured, but reliable chain data still requires `MTDATA_OPTIONS_API_KEY`. QuantLib tools require `pip install QuantLib` and are independent of both MT5 and chain-provider access.

---

## Options Data

The options data tools are external-data helpers. Yahoo Finance is the default; mtdata negotiates an anonymous cookie and crumb, but this **best-effort fallback** can still reject requests (401/429). If you select `tradier` (or `auto` with a Tradier token), mtdata retries Yahoo once when Tradier is unavailable or misconfigured. To use reliable authenticated chains, add these values to `.env`:

```bash
MTDATA_OPTIONS_PROVIDER=tradier
MTDATA_OPTIONS_API_KEY=your_tradier_token
```

`TRADIER_TOKEN` and `TRADIER_API_KEY` are also accepted as token aliases; use
`MTDATA_OPTIONS_BASE_URL` only when overriding Tradier's default API base URL.

Run `options_provider_status` to see the configured vs. effective provider and
whether mtdata is using authenticated or best-effort fallback access. This is a
configuration-only check: `chain_request_supported` reports static capability,
while live reachability and data-readiness fields are `null` with
`chain_health_status=unknown_not_checked` until an actual chain tool runs:

```bash
mtdata-cli options_provider_status --json
```

An unsupported `MTDATA_OPTIONS_PROVIDER` value makes this status command fail
with `options_provider_invalid`. Its structured output preserves the configured
value and labels Yahoo separately as the effective fallback, so health checks
cannot mistake a typo for a valid Yahoo configuration.

`options_barrier_price` is a local QuantLib calculator and still works without options-chain provider access when you supply spot, strike, barrier, maturity, and volatility.

### If a provider does not answer

The answer names each provider that was asked and what went wrong. If Tradier
fails and Yahoo steps in, the first warning says so. If both fail,
`provider_attempts` lists both reasons and the last one gives the `error_code`:

| `error_code` | What happened | What helps |
|--------------|---------------|------------|
| `options_provider_rate_limit` | Too many requests | Wait for `retry_after_seconds` if it is given. mtdata itself waits five seconds at most, so that other tools are not held up |
| `options_provider_auth` | The provider refused the request | Tradier: check `MTDATA_OPTIONS_API_KEY`. Yahoo: try again later |
| `options_provider_timeout`, `options_provider_unreachable`, `options_provider_unavailable` | No answer, no connection, or a fault at the provider | Try again later |
| `options_provider_error` | The answer could not be read | Try again. If it stays, the provider has probably changed its format |
| `options_data_not_found` | The provider has no options for this symbol | Check the symbol |

### `options_expirations`

List available option expiration dates for a US-listed underlier. Write symbols
the usual way, such as `AAPL`, `SPX` or `BRK.B`: mtdata asks Yahoo for `^SPX` and
`BRK-B`, and Tradier for `SPX` and `BRK/B`. The answer names the spelling it used
as `provider_symbol` if it differs. Symbols of other countries, such as `VOD.L`
and `SHOP.TO`, are refused, because the same letters are often another company in
the US.

```bash
mtdata-cli options_expirations AAPL --json

# Options on the S&P 500 index
mtdata-cli options_expirations SPX --json
```

Compact output returns the nearest 12 dates by default. Use `--limit` and
`--offset` for bounded pages, or `--detail full` for the complete provider
calendar.

**Returns:** List of expiration dates available for the symbol. A symbol without
options is an error (`options_data_not_found`) and no empty list. For names that
brokers give to indices, such as `US500` or `USTEC`, `did_you_mean` then suggests
the index whose options are listed.

### `options_chain`

Fetch an options chain snapshot with filtering.

```bash
# Compact chain snapshot (calls + puts)
mtdata-cli options_chain AAPL --json

# Calls from the next live listed expiration
mtdata-cli options_chain AAPL --option-type call --json

# Filter by liquidity
mtdata-cli options_chain TSLA --min-open-interest 100 --min-volume 50 --json
```

| Parameter | Default | Description |
|-----------|---------|-------------|
| `symbol` | (required) | US-listed ticker. Venue suffixes such as `.L` and `.TO` are rejected |
| `--expiration` | (nearest live listed date) | Currently listed expiration date `YYYY-MM-DD`. The default is the nearest expiration that is still live in US equity hours, which can be 0DTE. Use `options_expirations` to pick a later date. When `option_chain_quality` is not `live_usable`, the response includes `warnings` and `remediation` pointing at `--expiration`. |
| `--option-type` | `both` | `call`, `put`, or `both` |
| `--min-open-interest` | 0 | Minimum open interest filter; must be at least 0 |
| `--min-volume` | 0 | Minimum volume filter; must be at least 0 |
| `--min-strike` / `--max-strike` | (none) | Inclusive strike bounds, applied before pagination |
| `--min-moneyness-pct` / `--max-moneyness-pct` | (none) | Inclusive moneyness bounds. Formula: `(strike / underlying_price - 1) * 100` |
| `--quote-usable-only` | false | Requires a provider option-quote timestamp. Yahoo and Tradier do not supply one, so this filter is rejected with `capability_unavailable` before the chain is queried. Use `last_trade_recent_and_market_two_sided` or `options_heston_calibrate` instead |
| `--max-quote-age-seconds` | (none) | Maximum option-quote age. Yahoo and Tradier do not supply quote timestamps, so this filter is rejected with `capability_unavailable` before the chain is queried |
| `--sort-by` | `nearest_strike` | `nearest_strike`, `strike`, `open_interest`, `volume`, or `moneyness_pct` |
| `--limit` | 20 compact; 200 full | Maximum contracts to return; must be at least 1 |
| `--offset` | 0 | Zero-based index of the first contract in this live page |

Chain results report exact filtered `available_count` (after side, liquidity,
strike, moneyness, and quote filters), `selection_order`, `retrieved_at`, and
the standard nested `pagination` object. Offset pages are independent live
queries, not a cursor over one immutable snapshot. Prefer strike/moneyness
filters and a larger `--limit` over paging when you need one consistent slice.

```bash
mtdata-cli options_chain AAPL --min-moneyness-pct 5 --max-moneyness-pct 10 --option-type put --json
mtdata-cli options_chain AAPL --limit 20 --offset 0 --json
```

Underlying quotes may include Yahoo `market_state` values. Treat them as venue
session labels, not mtdata freshness:

| `market_state` | Meaning |
|----------------|---------|
| `PREPRE` | Overnight / pre-pre-market |
| `PRE` | Regular pre-market |
| `REGULAR` | Regular cash session |
| `POST` | After-hours |
| `POSTPOST` | Post-after-hours / overnight |
| `CLOSED` | Officially closed |

`option_chain_quality` (`live_usable`, `partially_usable`, `unusable`) is the
actionability flag. `success: true` means the provider call succeeded, not that
quotes are live-tradable.

Each option row reports the provider's `contract_size` classification,
`contract_multiplier`, `settlement_type`, deliverable status, and
`premium_quote_unit`. Compact JSON keeps those safety fields explicit. A
provider-classified `REGULAR` US equity option has a multiplier of 100 and
physical delivery of 100 shares. Cash-settled index options such as SPX/SPXW
and XSP keep multiplier 100, report `settlement_type: cash`, and do **not**
claim a physical deliverable. `REGULAR` never implies physical delivery by
itself. Convert a quoted bid, ask, or last price to cash premium only when the
row multiplier is known:

```text
cash premium = quoted premium × contract_multiplier
```

Expiration and chain results expose an `underlying_quote` envelope with venue,
exchange timezone, market state, quote source, and delay metadata when the
provider supplies it. That envelope describes the underlying quote only; it is
not the option-contract venue.

Every option row separately reports last-trade time (`contract_as_of`,
`contract_timestamp_source: provider_last_trade`) and quote freshness.
Yahoo and Tradier currently do not supply option quote timestamps, so
`quote_freshness` is `unknown` and `quote_usable_for_live_analysis` is false.
A recent last trade plus a two-sided market is reported as
`last_trade_recent_and_market_two_sided` and is **not** treated as a current
quote. Compact JSON always keeps `contract_data_stale`,
`quote_usable_for_live_analysis`, `last_trade_recent_and_market_two_sided`,
and `quote_freshness` on each row. `--quote-usable-only` and
`--max-quote-age-seconds` are live-quote filters; they are not last-trade
proxies and are rejected for the current Yahoo/Tradier providers.

Greeks are a stable nullable contract: `greeks_available`, `greeks_source`,
and `greeks_unavailable_reason`. Tradier may supply delta/gamma/theta/vega/rho.
Yahoo currently supplies implied volatility without Greeks. Compact JSON keeps
any Greeks that are present.

Provider timestamps up to 30 seconds ahead of the local clock are reported as
`clock_skew_within_tolerance` and are not marked stale solely for that skew.
Larger future skew is still treated as stale for live-decision safety, and the
response names the mismatch with `underlying_timestamp_warning` (also copied
into compact `underlying_quote`) so a real-time `is_delayed: false` quote is
never silently stale.

---

## QuantLib Barrier Option Pricing

### `options_barrier_price`

Price a European barrier option with QuantLib. The default is the analytic
continuous-monitoring Black–Scholes–Merton engine (`AnalyticBarrierEngine`,
Reiner–Rubinstein) with a single flat `--volatility`. Pass `--model heston`
plus the five calibrated Heston parameters to price with QuantLib's
`FdHestonBarrierEngine` instead. This is not the discrete-bar TP/SL first-hit
tool; use [BARRIER_FUNCTIONS.md](BARRIER_FUNCTIONS.md) for that.

By default, QuantLib pricing assumes the `UnitedStates.NYSE` calendar and interprets `maturity_days` as calendar days. Override `--calendar` and `--maturity-basis` for non-US or non-equity workflows.
When `--valuation-date` is omitted, mtdata uses the selected calendar's local
date when an IANA timezone is mapped (`UnitedStates.NYSE` →
`America/New_York`, `Japan` → `Asia/Tokyo`, `UnitedKingdom` →
`Europe/London`, `TARGET` → `Europe/Brussels`, `NullCalendar` → UTC).
Unmapped calendars use UTC and label
`valuation_date_source: utc_fallback` with a warning rather than claiming a
calendar-local date. Invalid calendars are rejected before any knocked-out
early return.

```bash
# A call that ends if price falls to 140 (a down-and-out call)
mtdata-cli options_barrier_price 150 --strike 155 --barrier 140 --maturity-days 30 --volatility 0.25 --json

# Up-and-in put (activates if price rises to barrier)
mtdata-cli options_barrier_price 150 --strike 145 --barrier 160 --maturity-days 60 --option-type put --barrier-type up_in --volatility 0.3 --json

# Heston finite-difference barrier using calibrated parameters
mtdata-cli options_barrier_price 150 --strike 155 --barrier 140 --maturity-days 30 --barrier-type down_out --model heston --heston-v0 0.04 --heston-kappa 1.5 --heston-theta 0.04 --heston-sigma 0.3 --heston-rho -0.5 --json

# Existing contract whose barrier was touched before valuation
mtdata-cli options_barrier_price 150 --strike 145 --barrier 160 --maturity-days 60 --barrier-type up_in --barrier-already-hit true --volatility 0.3 --json
```

| Parameter | Default | Description |
|-----------|---------|-------------|
| `spot` (positional) | (required) | Current spot price |
| `--strike` | (required) | Strike price |
| `--barrier` | (required) | Barrier level |
| `--maturity-days` | (required) | Days to expiry. Parts of a day count: `1.25` is 30 hours |
| `--option-type` | `call` | `call` or `put` |
| `--barrier-type` | `down_out` or `up_out` | `up_in`, `up_out`, `down_in`, `down_out`. Omitted, the option ends at the barrier: `down_out` if it lies below spot, otherwise `up_out`. The answer then says `barrier_type_derived: true` |
| `--barrier-already-hit` | `false` | Set `true` if price touched the barrier earlier in the life of the contract, even if it has come back since. Needs `--barrier-type`. The rebate of a knock-out counts as paid, so nothing is left of it |
| `--risk-free-rate` | 0.02 | Yearly risk-free rate, as a decimal fraction. The answer reminds you of the default if the option lasts longer than 90 days |
| `--dividend-yield` | 0.0 | Yearly dividend yield, as a decimal fraction |
| `--volatility` | (required) | Yearly volatility as a decimal fraction: `0.2` is 20%. No input matters more: this call costs 0.31 at 10%, 1.61 at 20% and 5.28 at 50%. Take `implied_volatility` of a similar option from `options_chain`, or `volatility_annualized` from [`forecast_volatility_estimate`](forecast/VOLATILITY.md). Not used with `--model heston` |
| `--model` | `black_scholes_merton` | `black_scholes_merton` (analytic flat-vol barrier) or `heston` (`FdHestonBarrierEngine`) |
| `--heston-v0` / `--heston-kappa` / `--heston-theta` / `--heston-sigma` / `--heston-rho` | (required with `--model heston`) | The five Heston parameters from `options_heston_calibrate` |
| `--rebate` | 0.0 | Knock-out: paid if the barrier is hit. Knock-in: paid at expiry only if the barrier is never hit |
| `--valuation-date` | mapped calendar local date | Valuation date in `YYYY-MM-DD`; omitted uses the calendar's IANA local date, or UTC with `utc_fallback` when unmapped |
| `--calendar` | `UnitedStates.NYSE` | Calendar of QuantLib, for example `NYSE`, `TARGET`, `UnitedKingdom` or `NullCalendar`. A wrong name returns the list of valid ones |
| `--maturity-basis` | `calendar_days` | Interpret `--maturity-days` as `calendar_days` or as whole `business_days` in the selected calendar |

**Barrier types explained:**

| Type | Meaning |
|------|---------|
| `up_in` | Option activates when price rises through barrier |
| `up_out` | Option deactivates when price rises through barrier |
| `down_in` | Option activates when price falls through barrier |
| `down_out` | Option deactivates when price falls through barrier |

The answer has a warning if the contract is probably not the one you mean: if
price is beyond the barrier already, or if the option can never pay, such as an
`up_out` call whose strike lies above the barrier.

**Returns:** the price per unit of the underlying and its Greeks, that is how
much the price changes when something else does:

| Field | Meaning |
|-------|---------|
| `delta` | Change of the price if spot rises by 1 |
| `gamma` | Change of delta if spot rises by 1 |
| `vega_per_vol_point` | Change of the price if volatility rises by one point, for example from 20% to 21%. Missing with `--model heston`, which has no single volatility |

`option_status` appears if the option has already ended (`knocked_out`) or
started (`knocked_in`). An option that is knocked in is priced as the plain
European option it has become. The tool sees only the spot you give it, so tell
it with `--barrier-already-hit` if price touched the barrier before. `--detail
full` adds the units, the assumptions of the calculation, and how the state of
the barrier was found (`barrier_state_source`).

QuantLib prices Heston barriers on a grid. The grid gives wrong prices, often
near zero, when variance is close to zero most of the time. mtdata therefore
prices two plain options on the same grid, whose exact price is known. If the
grid misses them by more than 0.5% of the knock-out price, the answer is the
error `heston_parameters_outside_engine_range` instead of a wrong price.
Parameters from `options_heston_calibrate` normally pass.

A rebate is a consolation payment. If spot knocks the option out now, the
rebate is due at once and is the whole price (`rebate_cashflow:
due_now_and_included_in_price`). After an earlier hit it counts as paid
(`paid_before_valuation`), so the price is 0. A rebate that somebody still owes
you is not part of this calculation.

---

## Heston Model Calibration

### `options_heston_calibrate`

Fit a **single-expiry** Heston smile from live options data. This is a
cross-sectional calibration to one expiration, not a term-structure fit.
Parameters such as `kappa` and `theta` are weakly identified from one slice
and should not be treated as general variance dynamics for other maturities.
The result is labeled `calibration_mode: single_expiry_fit`.

```bash
# Calibrate from call options
mtdata-cli options_heston_calibrate AAPL --option-type call --json

# Calibrate from the nearest eligible expiration with liquidity filters
mtdata-cli options_heston_calibrate TSLA --option-type both --min-open-interest 50 --min-volume 10 --max-contracts 30 --json
```

| Parameter | Default | Description |
|-----------|---------|-------------|
| `symbol` | (required) | Stock ticker |
| `--expiration` | (nearest eligible) | Specific expiration to calibrate against; when omitted, selects the nearest listed expiry at least 7 calendar days after the provider observation date |
| `--option-type` | `call` | `call`, `put`, or `both` |
| `--risk-free-rate` | 0.02 | Risk-free rate (decimal) |
| `--dividend-yield` | 0.0 | Dividend yield (decimal) |
| `--valuation-date` | provider observation date | Options-chain observation date in `YYYY-MM-DD`; an explicit value must match the provider snapshot date |
| `--min-open-interest` | 0 | Min open interest for contract selection; must be at least 0 |
| `--min-volume` | 0 | Min volume for contract selection; must be at least 0 |
| `--max-contracts` | 25 | Max contracts used in calibration; must be at least 5 |
| `--calendar` | `UnitedStates.NYSE` | QuantLib calendar for valuation timezone and the reported business-day `days_to_expiry` diagnostic. Calibration helper maturity is fixed to calendar days ending on the contract expiry (`NullCalendar`); this flag does not change helper dates |
| `--maturity-basis` | `calendar_days` | Basis for the reported `days_to_expiry` diagnostic. The Heston helper maturity is always anchored to the contract's calendar expiry date. |

Calibration requires a timezone-qualified `underlying_as_of` timestamp and at
least five two-sided contracts whose last trade is within 15 minutes of the
spot observation. Providers do not currently supply option quote timestamps, so
this gate is an explicit `last_trade_proxy` rather than quote freshness.
Contracts that fail timestamp, last-trade recency, two-sided quote, or
spot-skew checks are excluded before fitting. If fewer than five remain,
calibration is not attempted and returns `heston_contract_inputs_rejected`
with rejection counts.

`calibration_data_status: current` and `usable_for_pricing: true` therefore
qualify both the underlying and every selected contract. A stale underlying
sets `calibration_data_status: stale`, adds `stale_underlying_data` to
`pricing_usability_failures`, and returns `heston_calibration_rejected`. The
same failure contract applies to parameter and IV-error quality gates.
Calibrate a current, accepted snapshot before using the parameters to price an
option. Omit `--valuation-date` to derive it from the underlying observation.
When `--expiration` is omitted, calibration skips same-day and short-dated
contracts that do not meet its seven-calendar-day minimum.

US equity options such as AAPL and TSLA are American. Calibration still uses
QuantLib `HestonModelHelper` / `AnalyticHestonEngine` (European). When selected
contracts have `exercise_style=american`, the result sets
`american_surface_approximated_as_european=true` and warns that early exercise
is not modeled. Prefer cash-settled European index options (SPX/SPXW) when you
need a European surface. `usable_for_pricing` does not mean the American
premium was priced.

Every success and failure copies the chain's provider envelope: `provider`,
`providers_used`, `cached`, `retrieved_at`, and `underlying_quote` (including
market state). Use those fields to diagnose timestamp quality.

To price a barrier with the fitted smile, pass `--model heston` and the five
`params` values to `options_barrier_price`. That path uses a finite-difference
Heston barrier engine, not the analytic Black–Scholes barrier.

**Heston parameters returned:**

| Parameter | Symbol | Description |
|-----------|--------|-------------|
| `v0` | v₀ | Initial variance |
| `kappa` | κ | Mean reversion speed |
| `theta` | θ | Long-term average variance |
| `sigma` | σ | Volatility of volatility ("vol of vol") |
| `rho` | ρ | Correlation between asset and volatility processes |

**Use cases:**
- Smile-consistent barrier pricing via `options_barrier_price --model heston` and the five returned parameters
- Volatility smile/skew analysis
- European exotic option valuation inputs, with the American-to-European approximation labeled when it applies

---

## Quick Reference

| Task | Command |
|------|---------|
| List expirations | `mtdata-cli options_expirations AAPL` |
| Options chain | `mtdata-cli options_chain AAPL --option-type call` |
| Barrier option price | `mtdata-cli options_barrier_price 150 --strike 155 --barrier 140 --maturity-days 30 --volatility 0.25` |
| Heston calibration | `mtdata-cli options_heston_calibrate AAPL` |

---

## See Also

- [BARRIER_FUNCTIONS.md](BARRIER_FUNCTIONS.md) — MT5-based barrier probability analysis
- [forecast/VOLATILITY.md](forecast/VOLATILITY.md) — Volatility estimation methods
- [FINVIZ.md](FINVIZ.md) — Fundamental data
- [GLOSSARY.md](GLOSSARY.md) — Term definitions

Underlying quote `delay_seconds` is a delivery-delay duration in seconds, separate from timestamp age. If provider delay indicators disagree, `underlying_quote.delay_status` is `conflicting`, the raw indicators are retained, and no definitive `is_delayed` or delay duration is emitted.

Compact chains place identical explanatory reason strings in `shared_contract_status`, which applies to every returned contract. Each row retains its live-usability and Greeks-availability flags; differing reasons stay on their rows. Full detail retains every per-contract field.
