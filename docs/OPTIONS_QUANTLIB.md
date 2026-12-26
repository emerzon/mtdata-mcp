# Look up options and price barrier options

**Audience:** User

An *option* is the right to buy something (a *call*) or to sell it (a *put*) at a
fixed price, the *strike*, until a certain day. This page helps with two jobs:

- **Look up** the options on a US share, fund or index: prices, volatility and
  what they react to.
- **Price** a [barrier option](GLOSSARY.md#barrier-option) on your own machine.
  That is an option that starts or ends when the price touches a certain level.

Neither needs MetaTrader 5. If you want to know how likely a trade is to reach
its take-profit before its stop-loss, see
[BARRIER_FUNCTIONS.md](BARRIER_FUNCTIONS.md) instead.

```bash
# The options on Apple that expire next
mtdata-cli options_chain AAPL --json

# A call on something that costs 150. It ends if the price falls to 140
mtdata-cli options_barrier_price 150 --strike 155 --barrier 140 --maturity-days 30 --volatility 0.25 --json
```

**Dense terms:** [Implied volatility](GLOSSARY.md#volatility) · [QuantLib](GLOSSARY.md#quantlib) · [Heston](GLOSSARY.md#heston-model) · [Barrier option](GLOSSARY.md#barrier-option)

**Related:** [Barriers (MT5)](BARRIER_FUNCTIONS.md) · [Volatility](forecast/VOLATILITY.md) · [Finviz](FINVIZ.md) · [CLI](CLI.md) · [Glossary](GLOSSARY.md)

---

## Where the data come from

| | Yahoo | Tradier |
|---|-------|---------|
| Needs | nothing | an API key |
| Quotes | about 15 minutes old, without a time | with the time of each quote |
| Reliability | refuses some requests | good |

You start with Yahoo. If you have a key for [Tradier](https://documentation.tradier.com/),
put it into your `.env` file, and mtdata uses it from the next start on:

```bash
MTDATA_OPTIONS_API_KEY=your_tradier_token
```

If Tradier fails, Yahoo steps in, and a warning says so. More settings are in
[ENV_VARS.md](ENV_VARS.md#options-data). `options_provider_status` shows which
provider your settings lead to. It does not ask that provider, so run
`options_expirations` to see whether it answers.

Pricing happens on your machine with the library QuantLib (`pip install
QuantLib`) and needs no provider. Without QuantLib, option chains still work, but
they show the volatility of the provider, and those of Yahoo have no Greeks.

---

## Look up options

### `options_expirations`

List the dates on which options on a symbol expire.

```bash
mtdata-cli options_expirations AAPL --json

# Options on the S&P 500 index
mtdata-cli options_expirations SPX --json
```

You see the next 12 dates. `--limit` and `--offset` show others, and `--detail
full` shows all.

Write symbols the usual way, such as `AAPL`, `SPX` or `BRK.B`. mtdata asks Yahoo
for `^SPX` and `BRK-B`, and Tradier for `SPX` and `BRK/B`. If the spelling
differs from yours, the answer names it as `provider_symbol`. Symbols of other
countries, such as `VOD.L` and `SHOP.TO`, are refused, because the same letters
are often another company in the US. If you type the name that a broker gives to
an index, such as `US500`, `did_you_mean` suggests the one whose options are
listed.

### `options_chain`

Show the calls and puts for one expiration, with prices, volume, open interest
(contracts that are still held) and [implied volatility](GLOSSARY.md#volatility).

```bash
# The 20 contracts nearest to the price, for the next expiration
mtdata-cli options_chain AAPL --json

# Puts 5% to 10% below the price that expire in about a month
mtdata-cli options_chain AAPL --expiration 30d --option-type put --min-moneyness-pct -10 --max-moneyness-pct -5 --json

# Contracts that many people hold
mtdata-cli options_chain TSLA --min-open-interest 100 --min-volume 50 --sort-by open_interest --json
```

| Parameter | Default | Description |
|-----------|---------|-------------|
| `symbol` | (required) | US-listed share, fund or index, such as `AAPL`, `SPY` or `SPX` |
| `--expiration` | (next one that still trades) | A listed date such as `2026-07-17`, or a distance: `30d` takes the listed date nearest to 30 days from now. `options_expirations` lists all dates |
| `--option-type` | `both` | `call`, `put`, or `both` |
| `--min-open-interest` / `--min-volume` | 0 | Leave out contracts that few people hold or trade |
| `--min-strike` / `--max-strike` | (none) | Range of strikes. Both ends belong to it |
| `--min-moneyness-pct` / `--max-moneyness-pct` | (none) | The same as a distance from the price in percent: `-5` is 5% below |
| `--quote-usable-only` | false | Show only contracts with a current bid and ask. Needs Tradier, because Yahoo does not say when it quoted |
| `--max-quote-age-seconds` | (none) | Show only contracts whose quote changed that recently. Needs Tradier, too |
| `--sort-by` | `nearest_strike` | `nearest_strike`, `strike`, `open_interest`, `volume`, or `moneyness_pct` |
| `--limit` | 20 (200 with `--detail full`) | Most contracts to show |
| `--offset` | 0 | Contracts to skip, for the next page. Each page is a new request, so prices can move in between |

If a filter leaves nothing, the warning names it and says what there is instead,
for example the largest open interest.

**Reading the answer.** Each row in `options` is one contract. What all of them
have in common is told once in `shared_contract_status`. `days_to_expiry` counts
from the time of the quotes to the end of the contract, so you can pass it to
`options_barrier_price --maturity-days` as it is.

**Volatility and Greeks.** `implied_volatility` is the yearly volatility at which
the quotes make sense: `0.25` is 25%. mtdata works it out from the middle of bid
and ask, for each strike from the side that is out of the money, because there it
shows best. So the call and the put at a strike share one value. The forward
price that this needs comes from the chain itself: it is the strike at which a
call and a put cost the same. If that side has no bid or no ask, or only those of
an earlier day, you see the volatility of the provider.
`implied_volatility_source` tells which one you have, and
`implied_volatility_as_of` how old that of Tradier is, up to about an hour.

The Greeks tell how much the price of the option changes:

| Field | Change of the price |
|-------|---------------------|
| `delta` | if the underlying rises by 1 |
| `gamma` | of delta itself, if the underlying rises by 1 |
| `theta_per_day` | after one calendar day |
| `vega_per_vol_point` | if volatility rises by one point, for example from 25% to 26% |

Tradier sends them (`greeks_source: tradier`, with their time in
`greeks_as_of`). For Yahoo, QuantLib works them out from the volatility.

**Can you rely on the prices?** `success: true` means that the provider
answered, not that you can trade at these prices. `option_chain_quality` sums up
the quotes:

| Value | Meaning |
|-------|---------|
| `quote_freshness_unavailable` | The usual value with Yahoo. There are bids and asks, but Yahoo does not say how old they are. `newest_trade_at` is the best hint |
| `live_usable` | Every contract shown has a current bid and ask |
| `partially_usable` | Some have. `quote_usability_reason` says what is wrong with the others |
| `unusable` | None has, often because the US market is closed |
| `no_contracts` | No contract passes your filters |

With Tradier, a quote is current if it changed in the last 15 minutes. While the
market is open, an older one of the same day counts as well, because a quote
stands until somebody changes it. That only holds while the feed itself is
alive: `quotes_as_of` is its newest time.

**What a contract delivers.** One standard contract on a share or fund stands
for 100 shares, and its holder can exercise it on any day (`exercise_style:
american`). Options on an index such as SPX pay cash and are mostly exercised on
the last day only (`european`; those on OEX are American). `contract_multiplier`
turns a price into money:

```text
cost of one contract = ask × contract_multiplier
```

If it is missing, or if `multiplier_status` is not `standard`, the contract was
changed by a split or a merger. Look it up at your broker before you calculate.

**When a contract ends.** Most options live until 16:00 New York time on their
last day, and until 13:00 on half days such as Christmas Eve. The monthly options
on SPX, NDX, RUT and DJX, and all on VIX, are settled at the open of that day, so
their last chance to trade is the day before. `expires_at` has the exact time.

**The price of the underlying** has its own age in `underlying_data_age_seconds`.
Yahoo's `market_state` tells which session it is from:

| `market_state` | Meaning |
|----------------|---------|
| `PREPRE` | Night, before the pre-market |
| `PRE` | Pre-market |
| `REGULAR` | Regular session |
| `POST` | After-hours |
| `POSTPOST` | Night, after the after-hours session |
| `CLOSED` | Closed |

If Yahoo contradicts itself about the delay of that price, a warning says so and
`is_delayed` is left out. A price from the future means that the clock of your
computer is slow. Turn on time synchronisation then, because all ages are wrong.

---

## Price a barrier option

### `options_barrier_price`

Price a barrier option. You type the price of the underlying (*spot*), the
strike, the barrier, the time to expiry, and the volatility.

```bash
# A call that ends if the price falls to 140 (a down-and-out call)
mtdata-cli options_barrier_price 150 --strike 155 --barrier 140 --maturity-days 30 --volatility 0.25 --json

# A put that starts if the price rises to 160 (an up-and-in put)
mtdata-cli options_barrier_price 150 --strike 145 --barrier 160 --maturity-days 60 --option-type put --barrier-type up_in --volatility 0.3 --json

# The same put after the price has touched 160
mtdata-cli options_barrier_price 150 --strike 145 --barrier 160 --maturity-days 60 --option-type put --barrier-type up_in --barrier-already-hit true --volatility 0.3 --json
```

| Parameter | Default | Description |
|-----------|---------|-------------|
| `spot` (positional) | (required) | Price of the underlying now |
| `--strike` | (required) | Price at which the option lets you buy or sell |
| `--barrier` | (required) | Price that starts or ends the option |
| `--maturity-days` | (required) | Days to expiry. Parts of a day count: `1.25` is 30 hours |
| `--option-type` | `call` | `call` or `put` |
| `--barrier-type` | `down_out` or `up_out` | See below. Omitted, the option ends at the barrier: `down_out` if it lies below spot, otherwise `up_out`. The answer then says `barrier_type_derived: true` |
| `--barrier-already-hit` | `false` | Set `true` if price touched the barrier earlier in the life of the contract, even if it has come back since. Needs `--barrier-type` |
| `--volatility` | (required) | Yearly volatility as a decimal fraction: `0.2` is 20%. No input matters more: the first example costs 0.31 at 10%, 1.61 at 20% and 5.28 at 50%. Take `implied_volatility` of a similar option from `options_chain`, or `volatility_annualized` from [`forecast_volatility_estimate`](forecast/VOLATILITY.md) |
| `--risk-free-rate` | 0.02 | Yearly interest rate as a decimal fraction. If the option lives longer than 90 days, the answer reminds you of the default |
| `--dividend-yield` | 0.0 | Yearly dividend yield as a decimal fraction. For a currency pair, the interest rate of the first currency |
| `--rebate` | 0.0 | Consolation payment: for a knock-out if the barrier is hit, for a knock-in at expiry if it never is |
| `--model` | `black_scholes_merton` | One volatility for all prices, or `heston` for a volatility that moves (see [below](#fit-the-smile)) |
| `--heston-v0` / `--heston-kappa` / `--heston-theta` / `--heston-sigma` / `--heston-rho` | (required with `--model heston`) | The five numbers from `options_heston_calibrate`. They replace `--volatility` |
| `--valuation-date` | (today) | Day for which to price, `YYYY-MM-DD` |
| `--maturity-basis` | `calendar_days` | `business_days` counts `--maturity-days` in trading days |
| `--calendar` | `UnitedStates.NYSE` | Whose trading days count, and in which time zone today is. For example `TARGET`, `UnitedKingdom` or `NullCalendar`. A wrong name returns the list of valid ones |

| Barrier type | Meaning |
|--------------|---------|
| `down_out` / `up_out` | A *knock-out*: the option ends when price falls or rises to the barrier |
| `down_in` / `up_in` | A *knock-in*: the option starts when price falls or rises to the barrier |

**Reading the answer.** `price` is for one unit of the underlying. The other
numbers tell how much it changes when something else does:

| Field | Meaning |
|-------|---------|
| `delta` | Change of the price if spot rises by 1 |
| `gamma` | Change of delta if spot rises by 1 |
| `vega_per_vol_point` | Change of the price if volatility rises by one point, for example from 20% to 21%. Missing with `--model heston`, which has no single volatility |

`option_status` appears if the option has already ended (`knocked_out`) or
started (`knocked_in`). A warning tells you if the contract is probably not the
one you mean: if price is beyond the barrier already, or if the option can never
pay, such as an `up_out` call whose strike lies above the barrier. `--detail
full` adds the units and the assumptions.

**What the calculation assumes**

- The option can be exercised on its last day only (a *European* option).
- The barrier is watched all the time. If your contract only looks at the closing
  price, it is touched less often: a knock-out is then worth more than this price,
  and a knock-in less.
- Dividends flow evenly, like interest. For a single dividend within the life of
  the option, pass `dividend / spot / years to expiry`: a dividend of 0.50 on a
  share at 150 in the next 30 days is `0.5 / 150 / (30 / 365)`, or
  `--dividend-yield 0.041`.
- If spot has just knocked the option out, its rebate is due at once and is the
  whole price (`rebate_cashflow: due_now_and_included_in_price`). After an earlier
  hit it counts as paid (`paid_before_valuation`), and nothing is left.
- With `--model heston`, QuantLib calculates on a grid, which goes wrong if
  volatility is close to zero most of the time, and gets less exact over years.
  mtdata therefore prices two plain options on the same grid, whose exact price is
  known. If the grid misses them by more than 0.5% of the knock-out price, you get
  the error `heston_parameters_outside_engine_range` instead of a wrong price. A
  price that passes is usually within 1% of the truth and can be off by 5%, or by
  10% if the option costs less than about 0.3% of spot.

---

## Fit the smile

### `options_heston_calibrate`

Real markets do not have one volatility for all strikes: options far below the
price are usually dearer. This pattern is called the *smile*. Barrier options
depend on it, so one flat volatility can misprice them badly. This tool fits
[Heston's model](GLOSSARY.md#heston-model), in which volatility itself moves, to
the smile of one expiration. It returns five numbers for `options_barrier_price`.

```bash
# Fit the options that expire in about a month
mtdata-cli options_heston_calibrate AAPL --expiration 30d --json

# Then price a barrier option that ends at about the same time
mtdata-cli options_barrier_price 230 --strike 230 --barrier 255 --maturity-days 30 --model heston --heston-v0 0.075 --heston-kappa 3 --heston-theta 0.0685 --heston-sigma 0.78 --heston-rho -0.6 --json
```

| Parameter | Default | Description |
|-----------|---------|-------------|
| `symbol` | (required) | US-listed share, fund or index |
| `--expiration` | (next one at least 7 days away) | A listed date, or a distance such as `30d` |
| `--option-type` | `otm` | `otm` takes the options that are out of the money on both sides. Their volatilities are the most exact. `call`, `put` and `both` also take those in the money |
| `--risk-free-rate` | 0.02 | Yearly rate as a decimal fraction. It hardly matters here |
| `--dividend-yield` | (from the quotes) | Yearly dividend yield. Omit it, and the forward price comes from the chain itself |
| `--min-open-interest` / `--min-volume` | 0 | Leave out contracts that few people hold or trade |
| `--max-contracts` | 25 | Most contracts to fit, at least 5. They are spread evenly over the smile |

**Reading the answer**

| Field | Meaning |
|-------|---------|
| `params` | The five numbers for `options_barrier_price --model heston`. `note` says for which maturity they are |
| `usable_for_pricing` | Whether the model comes close enough to the quotes. If not, the answer is the error `heston_calibration_rejected`, with the numbers for a look |
| `calibration_error_rmse`, `calibration_error_limit` | How far the model misses the volatilities on average, and how far it may: half of the usual spread, but between 0.01 and 0.03. `0.01` is one point of volatility |
| `calibration_data_status` | `current`; `delayed` if the newest sign of life in the chain is more than a minute old; `last_session` if the market is closed |
| `days_to_expiry`, `risk_free_rate`, `dividend_yield` | What to pass on to `options_barrier_price`. The dividend yield is there only if the price of the stock and the quotes are from the same minute. If you give none, it is what the forward price implies at this rate, so it can be negative, and it only fits together with the rate |

**What the numbers mean**

| Parameter | Description |
|-----------|-------------|
| `v0` | Variance now, the square of volatility. 0.0625 is a volatility of 25% |
| `theta` | Variance in the long run |
| `kappa` | How fast variance returns from `v0` to `theta` |
| `sigma` | How much variance itself moves. It bends the smile |
| `rho` | Whether volatility rises when the price falls (below 0) or rises with it. It tilts the smile |

One expiration does not show `kappa` and `theta`, so they are set: `kappa` to 3,
and `theta` to the variance at the money (`fixed_parameters`). The numbers
therefore fit options that end at about the same time. Calibrate again for
another maturity.

**When it works.** The tool needs at least five contracts with a bid and an ask.
US options trade from 9:30 to 16:00 New York time, and outside these hours Yahoo
mostly sends empty quotes. Yahoo's option quotes are about 15 minutes old, so its
parameters describe the market of that time. With Tradier they are current.

**How exact is it?** On made-up markets whose true model was known, barrier prices
from this fit were off by less than 0.5% in half of the cases, and by less than 2%
in 9 of 10, if the options ended within four months. For one or two years it was 2%
and 6%, because then it matters more how fast volatility returns to normal, and one
expiration does not show that. Real smiles are less regular, and
`calibration_error_rmse` tells how well yours fits.

---

## If a provider does not answer

The answer names each provider that was asked and what went wrong. If both
fail, `provider_attempts` lists both reasons, and the last one gives the
`error_code`:

| `error_code` | What happened | What helps |
|--------------|---------------|------------|
| `options_provider_rate_limit` | Too many requests | Wait for `retry_after_seconds` if it is given. mtdata itself waits five seconds at most, so that other tools are not held up |
| `options_provider_auth` | The provider refused the request | Tradier: check `MTDATA_OPTIONS_API_KEY`. Yahoo: try again later |
| `options_provider_timeout`, `options_provider_unreachable`, `options_provider_unavailable` | No answer, no connection, or a fault at the provider | Try again later |
| `options_provider_error` | The answer could not be read | Try again. If it stays, the provider has probably changed its format |
| `options_data_not_found` | The provider has no options for this symbol | Check the symbol |
| `options_expiration_not_listed` | No options expire on that day | Choose one of the `expirations` in the answer |

---

## Quick Reference

| Task | Command |
|------|---------|
| Which provider is used | `mtdata-cli options_provider_status` |
| Expirations | `mtdata-cli options_expirations AAPL` |
| Calls for the next expiration | `mtdata-cli options_chain AAPL --option-type call` |
| Price of a barrier option | `mtdata-cli options_barrier_price 150 --strike 155 --barrier 140 --maturity-days 30 --volatility 0.25` |
| Heston's model for a month | `mtdata-cli options_heston_calibrate AAPL --expiration 30d` |

---

## See Also

- [BARRIER_FUNCTIONS.md](BARRIER_FUNCTIONS.md) — MT5-based barrier probability analysis
- [forecast/VOLATILITY.md](forecast/VOLATILITY.md) — Volatility estimation methods
- [FINVIZ.md](FINVIZ.md) — Fundamental data
- [GLOSSARY.md](GLOSSARY.md) — Term definitions
