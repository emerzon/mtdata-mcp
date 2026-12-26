# Trading risk analytics

**Audience:** User

**Read-only** tools for sizing, tail risk, and stress tests. They inspect the account and open positions — they **never** place, modify, or close orders. Pair them with [TRADING_SAFETY.md](TRADING_SAFETY.md) when you move from analysis to execution.

| Tool | Answers |
|------|---------|
| `trade_risk_analyze` | “How big can this trade be?” and “How much am I risking right now?” |
| `trade_var_cvar_calculate` | “How much can my open positions lose in a day?” |
| `trade_stress_test` | “What happens to open positions under these price shocks?” |

**Dense terms:** [Fixed-fraction sizing](GLOSSARY.md#fixed-fraction-sizing) · [Kelly](GLOSSARY.md#kelly-criterion) · [VaR](GLOSSARY.md#var-value-at-risk) · [CVaR / ES](GLOSSARY.md#cvar-conditional-var--expected-shortfall) · [Drawdown](GLOSSARY.md#drawdown)

**Related:** [Sample trade](SAMPLE-TRADE.md) · [Advanced playbook](SAMPLE-TRADE-ADVANCED.md) · [Guardrails](ENV_VARS.md#trade-guardrails) · [Barriers](BARRIER_FUNCTIONS.md)

---

## `trade_risk_analyze`

Analyzes current open/pending risk and, when given a proposed entry and stop, sizes a
new trade. Supports two sizing methods: fixed-fraction and Kelly.

```bash
# Current portfolio risk only
mtdata-cli trade_risk_analyze --json

# Size a new long: risk-based volume from entry + stop
mtdata-cli trade_risk_analyze EURUSD --direction long --entry 1.0850 --stop-loss 1.0800 --sizing '{"method":"fixed_fraction","risk_pct":1.0}' --json
```

| Parameter | Default | Description |
|-----------|---------|-------------|
| `symbol` | — | Symbol for new-trade sizing; omit for portfolio-only risk. |
| `sizing` | — | JSON object selecting `fixed_fraction` with `risk_pct`, or `kelly` with its edge inputs and cap. Risk percentages use percentage points (`1` means 1%) and must be in `(0, 100]`. |
| `strict_risk` | `true` | Refuse the trade if the smallest volume of your broker risks more than you want. With `false`, the tool proposes that volume. |
| `include_pending` | `true` | Include contingent stop-loss risk from pending orders in portfolio totals. |
| `direction` | — | `long`/`short` (aliases accepted) for the proposed trade. |
| `entry` | — | Proposed entry price. With `symbol`+`stop_loss` but no entry, it is resolved from the latest tick (ask for long, bid for short, mid otherwise). A crossed, stale, closed, or otherwise non-live quote is retained only for geometry context: the candidate returns `quote_not_live_ready`, no `suggested_volume`, and must be refreshed before sizing. Provide an explicit entry only for research-only geometry. |
| `stop_loss` | — | Proposed stop (alias `sl`). Required to compute risk-based volume. |
| `take_profit` | — | Optional target (alias `tp`) for reward/risk context. |

The answer begins with the size of the new trade in `position_sizing`, or, without one,
with what is at risk already in `portfolio_risk`. `tickets_without_stop_loss` names the
positions and orders whose loss nothing limits. `--detail full` adds units, the steps of
the calculation, and more columns for each position.

`sizing.risk_pct` limits what the new trade can lose at its stop, as a share of the
account equity. It does not count what your other positions can lose. If you want a limit
for all of them together, set
[`MTDATA_TRADE_MAX_RISK_PCT_OF_EQUITY`](ENV_VARS.md#trade-guardrails).

The loss at the stop includes the commission for opening and closing the trade, so
that the whole loss stays within `risk_pct`. mtdata learns it from what your account
paid in this symbol during the last year, and shows it as `commission_per_lot`. If
there are no such trades yet, a warning says that no commission is counted. Then name
it yourself, in basis points of the traded value per fill: `--commission-bps-per-side 0.3`
is 3.30 per lot for opening EURUSD at 1.10, and as much for closing. Slippage,
a price gap beyond the stop, and swaps are never included, because nobody knows them
beforehand.

Candidate validation splits geometry from sizing eligibility.
`geometry_valid` is true when direction, stop, and target are internally
consistent. `sizing_eligible` is true only when a proposed volume can be
executed under account safety and mtdata volume guardrails.
`candidate_valid: true` means both the geometry is valid and, when sizing was
requested, the candidate is sizeable. A trade that `trade_place` would refuse is
blocked too: the symbol does not allow the direction, or the stop or target is
closer to the price than the broker allows. The error then names the nearest
price that works. If direction, stop, or target is invalid,
or sizing was requested and blocked (critical margin, guardrail volume, or a
non-live quote), the response returns `success: false`, `candidate_valid: false`,
`candidate_status: invalid` or `blocked`, and a structured `error_code` and
`position_sizing_error`; CLI callers receive a nonzero exit status. The same happens
if the smallest volume of your broker risks more than you want, or if the Kelly
formula finds no edge. The short
answer then shows only the candidate and the reason. Your account and portfolio
were still read, as `portfolio_snapshot_status: available` says, and
`--detail full` shows their figures.

`suggested_volume` can be smaller than your risk would allow. `sizing_notes` then says
why, and `unconstrained_volume` how large it would have been:

- One of your [limits](ENV_VARS.md#trade-guardrails) allows no more. All of them count, as
  in `trade_place`, also those for the whole account.
- The broker allows no more in one order, or in one direction.
- More would take too much margin. The size keeps the margin level above 150%, or above
  120% if it is below 150% already, and leaves enough free margin for the loss at the stop.
  Both limits are higher if your broker calls for margin earlier.

If no volume is left, the error says why. It is also an error if your risk would need more
margin than you have at all. `affordable_volume` then names a size that keeps the account in
good shape, if there is one.

### Kelly sizing

Set `sizing.method=kelly` and supply edge statistics in the same JSON object:

```bash
mtdata-cli trade_risk_analyze EURUSD --direction long --entry 1.0850 --stop-loss 1.0800 --sizing '{"method":"kelly","win_rate":0.55,"avg_win":1.4,"avg_loss":1.0,"fraction_multiplier":0.5,"max_risk_pct":2.0}' --json
```

| Parameter | Default | Description |
|-----------|---------|-------------|
| `sizing.win_rate` | — | Win probability as a fraction in `[0, 1]`. |
| `sizing.avg_win` | — | Average win in R, where 1R is the amount lost when the stop is hit. A win of twice that amount is `2.0`. |
| `sizing.avg_loss` | — | Average loss in R, as a positive number. It is `1.0` when losers always exit at the stop, and higher when gaps or slippage make them worse. |
| `sizing.fraction_multiplier` | `0.5` | Multiplier on the raw Kelly fraction (half-Kelly = `0.5`). |
| `sizing.max_risk_pct` | `2.0` | Hard cap on account risk in percentage points (`1` means 1%); must be in `(0, 100]`. |

The Kelly fraction is `win_rate − (1 − win_rate) / (avg_win / |avg_loss|)`, then scaled
by `sizing.fraction_multiplier` and capped by `sizing.max_risk_pct`. Without an edge, the tool answers with
the error `kelly_no_edge` and proposes no volume.

That fraction is what an average loss should cost, while the volume is sized from
the loss at the stop. If your losses average more than 1R, the risk is therefore
divided by `avg_loss`. Losses that average less than 1R do not increase the size.

`trade_journal_analyze` reports `avg_win` and `avg_loss` per position in account currency.
These averages are not Kelly inputs, because the size and the risk of your positions can vary.
Normalize each historical outcome to a consistent stake or initial risk before
computing the average return metrics supplied here. Values larger than 10 are
rejected as currency-like rather than R-multiples.

Portfolio stop risk is the gross sum of each ticket's remaining loss from its
current MT5 mark to its stop. This measures equity at risk now; it does not reuse
the original entry-to-stop loss after unrealized P&L has changed. It is a
conservative path-risk measure, not a same-symbol net-exposure estimate; a path
can trigger both sides of a hedge sequentially. Pending-order stop risk is
reported separately as contingent and is included in the total only when
`include_pending=true`. For stop-limit orders, the risk and notional entry is
the `price_stoplimit` limit leg where a position can open, not the
`price_open` stop trigger. Full output retains both prices and identifies the
selected `entry_price_basis`.

The money at risk at a stop, or gained at a target, comes from MT5's own profit
calculator, which converts currency at that price. This matters when your account
currency comes first in the pair. In a USD account, a long USDJPY position with a
stop 5% away loses 5.26% of its value, not 5%, because the yen loss is converted
at the lower USDJPY rate. The reported `risk_tick_value` and `reward_tick_value` are
averages over the whole distance.

`trade_place` previews and the wallet-risk guardrails value the stop in the same way, but
they leave the commission out of the risk. If your past deals in the symbol carried one,
the preview shows it next to the risk: `commission_currency` is what opening and closing
cost, and `reward_risk_after_commission` is the ratio with it, as `reward_risk_ratio` is in
`trade_risk_analyze`. If MT5's calculator gives no answer, all of them
fall back to the broker's published tick values: the loss-side value for risk and the
profit-side value for reward, then any other positive one.

The short answer has one row for each position and order: ticket, side, volume, prices,
and what it can lose at its stop. If all of them have a stop that still limits the loss,
`total_risk_currency` and `total_risk_pct` add these up. If not, there is no total:
`quantified_risk_currency` and `quantified_risk_pct` then cover only the trades whose loss
is known, and `risk_items_quantified` says how many these are.

`notional_value` and portfolio notional fields are linearized account-currency
exposures derived from the broker's tick value and tick size. The per-position
`contract_price_product` diagnostic preserves raw `volume × contract_size × price`
with the explicit unit `contract_size_times_price`; it must not be compared with
account equity or summed across unlike instruments.

`trade_get_open` uses the same distinction on each position row.
`notional_account` is in the currency of the account, so you can compare it with
balance and equity. If broker tick economics are not available for a cross-currency
conversion, it is `null`. `--detail full` adds the reason in
`notional_account_unavailable_reason`, and `notional_quote`, the raw contract price
product in `notional_quote_currency`. Never sum `notional_quote` across instruments
with different quote currencies.

---

## `trade_var_cvar_calculate`

Estimates Value at Risk (VaR) and Conditional VaR (CVaR, a.k.a. Expected
Shortfall) for the current open positions — either the whole portfolio or a single
symbol. VaR is a loss that should be exceeded only rarely, for example in 5% of
cases at 95% confidence. CVaR is the average loss in those rare cases.

The defaults suit most accounts: they look one day ahead, as most loss limits do, and
replay past moves at today's volatility.

```bash
# How much can the portfolio lose in a day?
mtdata-cli trade_var_cvar_calculate --json

# In a week (five daily bars), at 99% confidence
mtdata-cli trade_var_cvar_calculate --horizon-bars 5 --confidence 0.99 --json

# Until the end of the next hourly bar
mtdata-cli trade_var_cvar_calculate --timeframe H1 --json

# One symbol, with past moves exactly as they were
mtdata-cli trade_var_cvar_calculate EURUSD --method historical --json
```

| Parameter | Default | Description |
|-----------|---------|-------------|
| `symbol` | — | Restrict to one symbol's exposure; omit for the full portfolio. |
| `timeframe` | `D1` | Bars to learn from, and the unit of `horizon_bars`. Together they are the holding period. |
| `lookback` | 8 weeks | Past bars to learn from: by default eight weeks, but at least 2,000 and at most 20,000 bars, so that several weekends are among them. With several symbols, only bars they share count; busier symbols are loaded further back to cover the same period. |
| `horizon_bars` | `1` | Holding period in bars of `timeframe`, by default one day. |
| `include_incomplete` | `false` | When true, the currently forming candle can enter the return series. Default uses only completed bars. |
| `confidence` | `0.95` | Confidence fraction (`0.95`, `0.99`); must satisfy `0.5 < confidence < 1`. |
| `method` | `filtered_historical` | `filtered_historical` (past moves at today's volatility), `historical` (past moves as they were), `parametric` (Gaussian), `cornish_fisher` (Gaussian adjusted for skew and fat tails), or `ewma` (historical with more weight on recent bars). See [Choosing a method](#choosing-a-method). |
| `ewma_decay` | `0.997` | For `method=ewma` only: weight kept per bar. The default halves a bar's weight after about 230 bars. |
| `min_observations` | `50` | Fewest past observations to accept. `sample_quality` separately checks whether enough of them lie in the tail. |

**Output:** `summary` begins with what you asked for: `var` and `cvar`, in money and in
percent of your equity. Then follow the confidence, the
[holding period](#how-long-the-holding-period-really-is), the worst loss of all
scenarios, the size of your book, and the period of the history. `--detail full` adds the
settings, the checks of the sample, and tables of positions, symbols, and the worst
observations.

Each past move is converted to account currency with MT5's profit calculator, so
moves in pairs such as USDJPY are converted at the new price. `pnl_model` is
`broker_profit_calculator`, or `tick_value_linear_sensitivity` if the tool had to fall
back to published tick values for a symbol. Your stop losses and targets don't count: the
estimate assumes that you keep all positions, so it can be larger than what your stops
allow. Spread changes, swaps, and option-like payoffs are not included either.

Every open position must have usable account-currency valuation and every
included symbol must have usable history. The tool returns
`portfolio_var_incomplete` instead of silently calculating a smaller portfolio
when any position lacks valuation inputs or any symbol history is unavailable.

One exception: a symbol that seems to trade no more, such as a halted stock or an
expired contract. Its last bar is more than five days older than those of your other
symbols, and older than after any pause before. It would take the volatility of the
whole portfolio back to that day, so it is left out. `omitted_symbols` and the first
warning name it: what it can lose is not in the figures.

### How long the holding period really is

The estimate reaches from the close of the last complete bar to the close of the next
one. A daily bar ends with the broker's day. So on a Friday morning the default covers
that Friday. After the close on Friday evening, it covers the weekend and all of Monday,
because the price gap over a weekend is a part of the next bar.

`holding_period` says how long the coming bars are likely to last, for example
`1 D1 bar, 3d 0h until 2026-12-21T22:00Z, 13h 0m from now`. The last part says how much of
that time is left. The figures always cover all of it: late in the day, one daily bar still
stands for a whole day. For the next hours alone, ask with `--timeframe H1` and the number of
hours in `--horizon-bars`.

The tool expects bars at all times of the week
at which there were some in the last four weeks. For forex, metals, and indices, it leaves
out 25 December and 1 January. It knows no other holiday that is ahead. But if you ask on a
weekend or on one of these two days, the next bar is the first one after it, also if your
market had closed early, as gold and indices do on Christmas Eve.

If your symbols trade at different hours, only bars that all of them share are used.
With bitcoin next to a US stock, "one H1 bar" can then last a whole night, and a warning
names the symbols that trade on meanwhile. Symbols that are never open at the same
time, such as US and Japanese stocks, share no H1 bars at all. The default, daily bars,
works for all of them.

### Choosing a method

- **`filtered_historical`** is the default. Markets alternate between calm and
  wild periods, so it divides each past move by the volatility expected just before
  it and replays it at the volatility expected now. That expectation follows recent
  bars (a bar's influence halves every 30 bars), the usual rhythm of the day, and the
  gaps after nights and weekends. For more than one bar it simulates 20,000 paths,
  always the same ones for the same data. `worst_simulated_pnl` can therefore exceed
  any loss in the history.
- **`historical`** counts every past move equally and as it was. It is easy to
  explain, but it reacts slowly when volatility changes.
- **`ewma`** is `historical` with more weight on recent bars (`ewma_decay`).
- **`parametric`** assumes a normal distribution and usually underestimates rare,
  large losses.
- **`cornish_fisher`** adjusts the normal distribution for skew and fat tails. The
  adjustment only fits mild deviations. For all others the tool uses `historical` and
  says so in `warnings`.

We compared the default with the earlier one (`historical` over 500 bars) on mixed
portfolios of forex, index, stock, and crypto symbols from one broker, for the next
bar on H1, H4, and D1. A 95% VaR should be exceeded 5% of the time. The new default
was exceeded in 4.5–6.0% of cases and the earlier one in 5.3–9.3%. At 99%, the figures
were 0.8–1.6% and 0.8–3.3%. In the first H1 or M15 bar after a weekend, losses exceed the
95% VaR 4–5% of the time, and the 99% VaR 1–2% of the time.

### Reading the sample checks

- If too few observations lie in the tail, `sample_quality` appears with the status
  `insufficient`, and a warning says how long a `lookback` you need. At 95% confidence the
  default method needs 100 past returns, and at 99% it needs 500. With `--detail full`
  you always see these checks.
- For longer holding periods, `historical` compares overlapping windows, which mostly
  repeat each other. `effective_observations` counts the independent ones. The
  default method doesn't have this problem.
- With less than a week of history, the tool cannot know whether a night or weekend is
  ahead, and with fewer than four weekends it knows little about their price gaps. A
  warning says so.
- MT5 loads bars on demand. A warning tells if recent ones are still missing after a
  short wait, or if a symbol has less than 90% of the bars that the tool asked for. Run
  the command again. If the number stays the same, the history of your broker begins there.
- `data_start` and `data_end` give the history used. They are closing times of bars.
- `--include-incomplete` adds the bar in progress. The reading is more current, but
  the last observation is then a partial bar.

---

## `trade_stress_test`

Applies deterministic percentage price shocks to open positions and reports the P&L
impact. Useful for "what if EURUSD drops 2% and everything else 3%?" scenarios.

```bash
# Per-symbol shocks
mtdata-cli trade_stress_test --shocks '{"EURUSD":-2.0,"GBPUSD":-1.5}' --json

# Compact wildcard shock applied to every position without an explicit entry
mtdata-cli trade_stress_test --shocks '*=-3' --detail full --json
```

| Parameter | Default | Description |
|-----------|---------|-------------|
| `shocks` | (required) | Per-symbol percentage shocks as JSON or compact `key=value` pairs, e.g. `{"EURUSD": -2.0}` or `EURUSD=-2`. Use `"*"` / `*=-3` as a fallback for symbols without an explicit entry. Each shock must be finite and **greater than -100**. `-100` is rejected because it would imply a zero or negative price; model a near-total wipeout with a shock such as `-99.99`. |
| `include_unshocked` | `false` | Include positions that received no shock (no exact match and no `"*"` fallback). |
| `detail` | `compact` | `full` adds per-position diagnostics. |

**Output** is a list of `items` (one per evaluated position) with `ticket`, `symbol`,
`side`, `volume`, `shock_pct`, `current_price`, `shocked_price`, and `pnl_impact`, plus
totals: `total_pnl_impact`, `positions_total`/`evaluated`/`shocked`, and — when account
metadata is available — `equity_before`/`equity_after`/`impact_pct`.
MT5's profit calculator converts each result at the shocked price. In a USD account,
a 20% fall in USDJPY therefore costs a long position 25% of its value. If the
calculator gives no answer, published tick values are used instead, and a position
is left out only when it has no usable tick value either.

A shock for a symbol without an open position changes nothing. A warning names it, and says
whether your broker knows the symbol at all, because a typing error would hide a loss.

---

## Caveats

- All three tools read live MT5 state; results change as positions and quotes move.
- A `None` position/order response from MT5 is a failed snapshot, not an empty
  book. Snapshot-dependent analytics return a `*_snapshot_unavailable` error;
  empty tuples/lists remain valid empty books.
- VaR/CVaR assume that future moves resemble past ones over the requested
  `horizon_bars` of the selected timeframe (default one day); they are not a
  guarantee of maximum loss.
- Stress shocks are fixed price moves. They do not model spread
  widening, gaps, swaps, or correlation breaks. A `-100` percent shock is not
  supported (exclusive minimum `-100`); use a near-total shock such as `-99.99`
  when you want almost complete loss of the shocked price.
- Kelly sizing is only as good as its inputs — estimate `win_rate` and the average
  win and loss in R from a sufficient out-of-sample track record.

## See also

- [BARRIER_FUNCTIONS.md](BARRIER_FUNCTIONS.md) — TP/SL hit probabilities
- [TRADING_SAFETY.md](TRADING_SAFETY.md) — Execution preview and guardrails
- [GLOSSARY.md](GLOSSARY.md) — VaR, CVaR, Kelly
- [SAMPLE-TRADE-ADVANCED.md](SAMPLE-TRADE-ADVANCED.md) — Risk gates in a full workflow
