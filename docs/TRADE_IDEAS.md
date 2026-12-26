# Trade ideas

**Audience:** User

Put a trade into numbers before you place it: where it starts, where it ends with a loss or a
gain, how many lots fit your risk, what it costs, and whether your broker would take the order.
One command answers all of that, and it **cannot** send an order.

It does not tell you whether to buy or to sell. No forecast does that reliably
([why](forecast/UNCERTAINTY.md#direction)), so the side stays your decision.

**Dense terms:** [Stop loss and take profit](GLOSSARY.md#tpsl-take-profit--stop-loss) · [Spread](GLOSSARY.md#spread) · [Lot](GLOSSARY.md#lot-size) · [Horizon](GLOSSARY.md#horizon) · [Dry-run](GLOSSARY.md#dry-run)

**Related:** [Sample trade](SAMPLE-TRADE.md) · [Barriers](BARRIER_FUNCTIONS.md) · [Trading risk](TRADING_RISK.md) · [Trading safety](TRADING_SAFETY.md) · [Web UI](WEBUI.md)

---

## Quick start

```bash
mtdata-cli trade_idea_compose EURUSD --direction long
```

This plans a purchase (`short` would be a sale) that may last 12 hourly bars, and gives a real
answer like this one:

```
decision: "The order passes every check, and its costs take 6.3% of the amount at risk. Nothing here speaks for going long, because forecasts do not tell the direction reliably."
order_ready: true
order:
  symbol: EURUSD
  order_type: BUY
  volume: 0.18
  stop_loss: 1.06596
  take_profit: 1.07146
entry: 1.06871
risk_currency: 49.5
risk_pct: 0.5
cost_pct_of_risk: 6.3
breakeven_win_rate: 0.52
prob_tp_first: 0.28
prob_sl_first: 0.3
prob_no_hit: 0.42
typical_move_pct: 0.257
forecast:
  method: ensemble
  price: 1.06854
  lower_price: 1.06419
  upper_price: 1.07291
```

| Field | Plain idea |
|-------|------------|
| `decision` | The result in words. "Stand down" names what speaks against the order, and `blockers` has the same as codes |
| `order_ready` | The order is valid and its costs are bearable. It does not mean that the trade is a good one |
| `order` | The arguments for `trade_place`. It is only there if `order_ready` is true |
| `entry` | The price that you would pay now: the ask if you buy, the bid if you sell |
| `risk_currency`, `risk_pct` | What you lose at the stop, in the currency of the account and in percent of your equity |
| `cost_pct_of_risk` | What spread, commission and slippage take of that amount |
| `breakeven_win_rate` | How often the target has to come first, among the trades that reach an exit. Below that, the trades lose money |
| `prob_tp_first`, `prob_sl_first`, `prob_no_hit` | How often the target comes first, the stop, or neither within the horizon ([more](#what-the-odds-are-worth)) |
| `typical_move_pct` | How far the price usually moves within the horizon |
| `forecast` | The price at the end of the horizon, with the range that holds in nine of ten cases. It is information, and the plan does not depend on it. The range covers the same time as the odds |

In this example, the target has to come first in 52% of the trades that reach an exit. Without a
trend it does so in 48% (0.28 of 0.58). The difference is what the trade costs you. To gain, you
need a reason of your own why the price should go your way more often than that.

### Both sides at once

Leave `--direction` out, and `plans` has one row for a purchase and one for a sale:

```bash
mtdata-cli trade_idea_compose EURUSD
```

None of them is checked as an order, so `order_ready` is false. Ask again with the side that you
have chosen.

---

## Stop, target and size

**Stop and target** are one typical move of the horizon away from the entry. A longer
`--horizon` or a longer `--timeframe` moves both further out. Or set the distances yourself, in
percent of the price:

```bash
mtdata-cli trade_idea_compose EURUSD --direction long --take-profit-pct 0.8 --stop-loss-pct 0.4
```

**The size** follows from the stop. With `--risk-pct 0.5`, which is the default, all your trades in
the symbol together may lose 0.5% of your equity at their stops. The commission counts, too, at the
rate that your account has paid in the symbol before. What open positions and waiting orders can
lose already is taken off, and a warning says so. The size is smaller if one of your
[limits](ENV_VARS.md#trade-guardrails), your free margin or your broker allows less. The warning
`volume_limited` then says why, and how large it would have been. Gaps can carry the price beyond
the stop, and then you lose more.

**Costs** are the current spread, the average commission of your own past deals in the symbol, and
0.2 basis points of slippage per fill (one basis point is 0.01%). Change them with
`--commission-bps-per-side` and `--slippage-bps`; in the Web UI, the field **Commission** sets the
first. The size counts the commission, too, but no slippage. From 10% of the amount at risk on
you get a warning. Above a third there is no order, because hardly any trade can pay that.

**The horizon** counts whole bars from now on: 12 hourly bars are the next 12 trading hours. It ends
the plan, but not the order: MetaTrader keeps a position until it reaches its stop or its target. If
neither has happened by then, closing it is up to you.

---

## When it says "Stand down"

| `blockers` | What it means | What you can do |
|------------|---------------|-----------------|
| `market_closed_weekend`, `quote_stale` and others about the quote | There is no current price to plan with | Ask again when the market is open |
| `price_moved_too_far` | Since the last complete bar, the price has moved further than is usual for the whole horizon, after news for example. Everything learned from past bars is out of date | Wait until the bar closes |
| `bars_out_of_date` | Prices arrive, but the last complete bar is too old. Perhaps MetaTrader is still loading newer ones | Wait for the next one |
| `volatility_unavailable` | There are too few bars to know how far the price usually moves | Use another timeframe |
| `costs_too_high` | Costs take more than a third of the amount at risk. `decision` names the largest part | Use a longer horizon or timeframe, or a wider stop |
| `risk_too_small_for_min_lot` | Even the smallest lot would risk more than you allow. `decision` says how much | Accept that risk with `--risk-pct`, or leave the trade |
| `risk_used_up` | Your trades in the symbol risk as much as you allow already | |
| `open_risk_unlimited` | One of them has no stop loss, so nothing limits what it can lose | Set a stop with `trade_modify` |
| `open_risk_unclear` | Nobody can tell what one of them may lose, for example because the price has passed its stop already | Look at them with `trade_risk_analyze` |

Other reasons are missing margin, a side that the broker does not allow, or a limit that you have
set ([Trading safety](TRADING_SAFETY.md)). Some of them only show up in the preview of the order.
Then the command ends with exit status 1, like any [refused preview](CLI.md#exit-codes). Every other
stand-down is a normal answer, with status 0.

---

## What the odds are worth

We compared them with the prices that followed, at 16,155 past moments of 14 markets on bars from
one minute to one day:

| Distance of both exits | Target first, calculated | Target first, seen |
|------------------------|--------------------------|--------------------|
| 1 typical move | 27% | 26% |
| 1.5 typical moves | 10% | 12% |
| 2 typical moves | 3% | 5% |
| 3 typical moves | 0.1% | 1.4% |

Prices make large moves more often than the calculation expects. So the odds are given as numbers
only up to 1.5 typical moves, and never below 1%. For all other exits, the answer says in `odds` how
often past prices came that far instead.

They know no trend, and so they are the same for both sides. `forecast_barrier_prob` shows what a
trend would change ([Barriers](BARRIER_FUNCTIONS.md)).

---

## From the plan to an order

`order` holds exactly the arguments of `trade_place`. Preview it first:

```bash
mtdata-cli trade_place EURUSD --order-type BUY --volume 0.18 --stop-loss 1.06596 --take-profit 1.07146
```

Nothing is sent as long as you do not add `--dry-run false`. Read
[Trading safety](TRADING_SAFETY.md) before you do, and use a demo account while you learn. A plan
gets old quickly: the levels belong to the price at `as_of`.

---

## Deeper detail

- **A look back:** `--as-of 2026-08-12T14:30:00Z` plans the trade at a past moment, without a volume
  and without a check of the order. Bars only keep their lowest spread, so the real costs were at
  least as high.
- **`--detail full`** adds the parts of the costs in `execution_costs`, all points of the forecast,
  the quote, the sizing and the whole preview.
- **Everywhere the same:** MCP clients call `trade_idea_compose`, HTTP clients
  [`POST /api/v1/trade-ideas`](WEB_API.md#post-apitrade-ideas), and the Web UI has the button
  **Idea**, which draws the plan on the chart.
- **Where the numbers come from:** the typical move is the `expected_move` of
  `forecast_volatility_estimate` in percent, the volume that of `trade_risk_analyze`, and the check
  of the order that of `trade_place`.
- **Not used:** support, resistance and other [price zones](LEVELS.md). They hold no better than any
  other price, so stop and target are not moved to them.
- For an overview of a market instead of one trade, see [Reports](REPORTS.md).
