# Trading safety runbook

**Audience:** User

If you only skim one trading doc, make it this one. The `trade_*` tools send **real requests** to the MT5 account currently logged into the terminal. This runbook covers previewing orders, validation, account guardrails, and broker quirks for `trade_place`, `trade_modify`, and `trade_close`.

> **These tools default to preview mode.** `dry_run` defaults to **`true`**. A
> request reaches MT5 only when you explicitly pass `--dry-run false` in the
> CLI or `dry_run=false` through Python/MCP. The Web API Tools path
> requires a configured `WEBAPI_AUTH_TOKEN` and matching Bearer header for
> every mutation-capable tool call, including previews. It additionally
> requires `"confirm": true` when `arguments` set `"dry_run": false` (an
> omitted `dry_run` is still a preview and does not need confirm).
> [MCP asks for neither](MCP.md#which-entry-point), over HTTP only for
> `MCP_AUTH_TOKEN` if you set one. Use a
> **demo account** until you trust your setup — mtdata
> has no separate paper-trading mode. `trade_idea_compose` is stricter: it is
> preview-only and has no live-send flag.

**Dense terms:** [Dry-run](GLOSSARY.md#dry-run) · [Trade guardrails](GLOSSARY.md#trade-guardrails) · [Slippage](GLOSSARY.md#slippage) · [Lot size](GLOSSARY.md#lot-size) · [TP/SL](GLOSSARY.md#tpsl-take-profit--stop-loss)

**Related:** [Trade ideas](TRADE_IDEAS.md) · [Risk analytics](TRADING_RISK.md) · [Env vars (guardrails)](ENV_VARS.md#trade-guardrails) · [CLI](CLI.md) · [Sample trade](SAMPLE-TRADE.md) · [Glossary](GLOSSARY.md)

---

## Golden rules

1. **Preview first** — `--dry-run true` until the request looks right.
2. **Demo while learning** — no simulated mode except an MT5 demo.
3. **Enable guardrails** on any account that can place orders ([Account guardrails](#account-guardrails)).
4. **Exact tickets** for modify/close; treat `--close-all` as nuclear.
5. **Protective levels** — every order needs a stop loss (`--require-stop-loss`, on by default); a take profit is optional. If your broker opens the position of a market order without the levels that you asked for, mtdata closes it again. A pending order that the broker stores without its stop is cancelled. That fail-safe cannot be switched off, but nobody looks when a pending order is filled later.
6. **Confirm the account** — every preview and every live answer names it, for example `account: "demo, ICMarketsSC-Demo"` ([if it changes](#if-another-account-is-logged-in)). To tell two logins of one kind on one server apart, compare `account_context_id` in `trade_account_info`, a hash of login and server. It does not hide the login: anybody who knows the server can find the number by trying all of them. The number itself is only in the full detail.

MT5 tickets and magic numbers are unsigned 64-bit identifiers. Ticket inputs
accept `1..18446744073709551615`; magic accepts
`0..18446744073709551615`, where zero is a real manual/untagged strategy scope,
not an omitted filter. Decimal input is parsed without floating-point
conversion. When an identifier exceeds JavaScript's exact integer range, JSON
responses also include a sibling such as `ticket_exact` or `magic_exact` as a
canonical decimal string and set
`identifier_encoding=decimal_string_in_exact_fields`.

---

## Preview with `--dry-run`

A dry run checks the request **without sending it to MT5**. Previews of
`trade_place`, `trade_modify`, and `trade_close` have `dry_run=true`,
`would_send_order=false`, and `preview_ok`, which says whether the request could
go out now.

The preview of `trade_place` takes the same steps as the live order, so both
refuse the same things:

```jsonc
{
  "success": true,
  "preview_ok": true,
  "dry_run": true,
  "would_send_order": false,
  "blockers": [],             // the codes of everything that would stop the order
  "account": "demo, ICMarketsSC-Demo",
  "estimated_fill_price": 1.1001,
  "sl_distance_pips": 51.0,   // in points if the symbol has no pips
  "candidate_risk": {         // in the currency of your account
    "risk_currency": 51.0,
    "risk_pct_of_equity": 0.51,
    "reward_currency": 99.0,
    "reward_risk_ratio": 1.94,
    "commission_currency": 0.7,          // for opening and closing, as in your past deals
    "reward_risk_after_commission": 1.9
  },
  "margin_required": 110.01,
  "margin_level_after_pct": 9090.1,
  "warnings": [ /* what you should know, but what does not stop the order */ ]
}
```

`risk_currency` and your [limits](#account-guardrails) leave the commission out. If
your past deals in the symbol carried one, `commission_currency` shows it, and
`reward_risk_after_commission` the ratio that is left.

An order that would not go out gives `success=false` and `preview_ok=false`.
`error` names all reasons at once, `blockers` their codes, and `remediation` what
you can do. `error_code` is the first of them, such as `missing_stop_loss`,
`quote_stale`, or `symbol_close_only`. If account guardrails refuse the order, it
also has `guardrail_blocked=true` and names the broken limits in `violations`. The
limits on symbol and volume come first and those on the risk of the account last,
so another limit can turn up once the order respects the first ones.

The previews of `trade_close` and `trade_modify` use the same rules as the live run, too,
and say whether your terminal may trade at all. If a close can reach more than one
position or order, the live run also needs `--confirm-close-all true`. The preview says so
in `required_confirmation`, but works without it. The CLI prints blocked previews and exits
`1`, or `2` if the request itself is wrong, for example without a stop loss
([exit codes](CLI.md#exit-codes)). A preview that is fine exits `0`.

A blocked preview leaves out the figures of the order that is not sent, such as
margin and distances. `--detail full` shows them, and for every preview the quote
with its age, the state of the account, the smallest distance that the broker
allows for stops, the allowed slippage, and what your guardrails decide, in
`guardrails_preview`.
If your guardrails do not count on a demo account but would stop the same order on
a real one, the preview and the live answer say so with the warning
`guardrails_would_block_live`.

An order without a comment gets one from mtdata, with a mark of its own:
`mtdata order 3f9a1c2b`. If MetaTrader's answer gets lost, mtdata finds the order
by this mark. Your own comment gets no mark, because you may look for your positions
by it.

`--comment` goes into the order or the closing deal as you wrote it, umlauts, brackets, and
emoji included. Only the length has a limit: 29 characters, and an emoji counts as two. Line
breaks become blanks. If your text has to change, the warning `comment_changed` shows how it
reads. The answer to a new order repeats it in `comment`; what the broker wrote is in
`broker_message`, with `--detail full` or after a failure. MetaTrader stores no comment
when an order is cancelled or a stop is moved.

**What mtdata checks itself,** in the preview and again before the live order: the
account, what the broker allows for the symbol, volume, quote, and prices with
their smallest distance from the market ([the whole list](#pre-trade-validation--broker-behavior)).
Margin, the loss at the stop, and the gain at the target come from MT5's own
calculators in your terminal, for a pending order at its entry price. What a market
order leaves of your margin is what MT5's trial check (`order_check`) expects: it knows
that an order against an open position needs less margin, or even frees some.

**What only the broker decides,** when the order arrives: the price, how much of the
order it fills, whether the margin still suffices, and whether it takes the stop and
target although the price has moved. The trial check does not know that either, and
finds nothing wrong with an order for a closed market, so mtdata uses only its figures.
A clean preview is therefore necessary, not sufficient.

---

## `trade_place`

Requires `symbol`, `volume`, and `order_type`.

| Flag | Default | Notes |
|------|---------|-------|
| `symbol` | — | Broker symbol |
| `--volume` | — | Lots (validated against broker min/max/step) |
| `--order-type` | — | See [Order types](#order-types) |
| `--price` | — | Entry for pending orders; **omit for market orders** |
| `--stop-loss` | — | Stop-loss price |
| `--take-profit` | — | Take-profit price |
| `--deviation` | twice the spread, at least 20 | How many points the price of a market order may be worse than the quote ([more](#slippage)) |
| `--require-stop-loss` | `true` | Refuse an order without a stop loss |
| `--expiration` | `GTC` | When a pending order ends ([more](#when-a-pending-order-ends)) |
| `--magic` | `MTDATA_ORDER_MAGIC` | Strategy identifier stamped on the order |
| `--comment` | mtdata's own | Free text, at most 29 characters |
| `--idempotency-key` | — | Any text that you use for this order only. A repeated request with it does not trade twice (kept for 24 hours) |
| `--dry-run` | `true` | Set `false` explicitly for live execution |
| `--detail` | `compact` | `full` adds what is behind a preview, or how a live order was sent and checked |

The answer to a live order names it in `ticket`: that is the number which
`trade_modify` and `trade_close` take. It is missing if the position of a filled
order is closed already or could not be found; look at `trade_get_open` then.
`order` has the number of the order in this case.

The stop loss and take profit go out with the order. mtdata then looks at the
position, and sets them in a second request if the broker has left them out. If they
still do not arrive, it closes the position again. This fail-safe is not optional.

Over HTTP, the header `Idempotency-Key` does the same as `--idempotency-key`
([how to use it](WEB_API.md#post-apitoolstool_nameinvoke)).

**Give each live order a key of its own.** If the connection breaks before you
have the answer, you cannot know whether the order went out. Send the same
request with the same `--idempotency-key` again:

- If the broker accepted the first request, nothing is sent. The answer has
  `duplicate=true` and `order_sent=false`, and `message` says what the first request
  did and how things are now: that the position is open with its stop, for example, or
  that it was closed in the meantime. `--detail full` adds the first answer itself, in
  `original_outcome`.
- If the first answer got lost, or mtdata was interrupted, for example with Ctrl-C,
  nothing is sent either. mtdata looks for the order on your account, by its comment
  and magic number, and also by its volume and prices if the comment is your own. Then
  it tells you what it has found. If there is no such order, the answer is
  `order_send_ambiguous`, or `idempotency_request_in_progress` if the first call may
  still be running, with the time of the first request. Then look yourself. If the order
  was not carried out, send it with a new key.
- If the broker clearly refused it, or nothing had been sent, the order is sent now.
- If another request was sent under this key, the answer has
  `error_code=idempotency_key_conflict`, names what differs, and says what became
  of the first order. Take a new key only if you want both. The close of a position
  needs another key than its order.

A key belongs to one account, so a rehearsal on a demo account does not get in the
way of the real order. Keys are stored in `MTDATA_TRADE_IDEMPOTENCY_DB`. Do not remove
this file: it is what keeps orders from being sent twice.

**If an order has to wait.** MetaTrader can be busy for a while, for example because a
program asks it for history that it must download first. mtdata does not send an order
that has waited for more than 30 seconds: the price may have moved, and nobody may be
waiting for the answer any more. The call answers `error_code=cancelled_before_send` with
`order_sent=false`. Look at the price, and send it again if you still want it. The same
goes for a change that raises the risk or gives a waiting order another price or end.
A close, or a stop that moves closer, goes out however late it is, because it only makes
you safer. In a chat it is held back as well, because an assistant that has given up may
have decided something else since.

**If you press stop in a chat.** An assistant can give up on a call while mtdata
still waits for MetaTrader. An order, change or close that was not sent yet then
stays unsent. A request that has gone out is completed, and a position that is open gets
its stop. If the broker refuses an order because the price has moved, mtdata
does not try it again. A close of several positions or orders ends where it is: the rest stays as it
was, and the log of the server names it. Only `--target all_exposure` runs to its end,
because the orders that it has cancelled by then may have protected your positions. After
a call that ended without an answer, look at `trade_get_open` and
`trade_get_pending`, or repeat it with the same `idempotency_key`.

```bash
# Preview a market buy with protective levels
mtdata-cli trade_place EURUSD --volume 0.10 --order-type BUY --stop-loss 1.0850 --take-profit 1.0950 --dry-run true

# Go live (only on the intended account)
mtdata-cli trade_place EURUSD --volume 0.10 --order-type BUY --stop-loss 1.0850 --take-profit 1.0950 --dry-run false
```

A wrong PC clock does not block an order as long as quotes arrive: mtdata
measures the clock against them and rates the quote by the corrected time. If no
new quote arrives to check the clock, a quote up to 30 seconds ahead of the PC
is still accepted; `--detail full` then shows `clock_reconciled` and
`local_clock_lag_seconds`. Larger leads and quotes older than 60 seconds stop a market
order; a pending order gets a warning. Quotes without a bid, without an ask, or with an
ask below the bid stop both. A spread of zero is fine. See
[If the PC clock is wrong](TIMESTAMPS.md#if-the-pc-clock-is-wrong).

### What became of a live order

`success=true` means that the whole market order is filled and has the stop and
target that you asked for, or that a pending order is waiting. If the price hit the
stop or target at once, `exit` shows at which price the position ended. If another
program has closed a part of the new position already, `position_volume` says how much
is still open. The answer uses the names of your request:

- `volume` is what was filled, or what is waiting, and `price` at which price.
- `stop_loss` and `take_profit` are those that the terminal shows, also for an order that
  waits. If the broker has chosen others than you, the warning `broker_adjusted` names both.
- `risk_currency` is what a filled order can lose up to its stop, in the currency of your
  account.
- A pending order has its end in `expiration` and `order_status=working`, or `filled` if the
  market took it at once.

`--detail full` adds how the order was sent and checked, such as `quoted_price`, the price
that you saw before the order.

If `success=false`, look at `error_code`, and at `remediation`, which names the next step:

| `error_code` | What happened |
|--------------|---------------|
| `order_send_ambiguous` | MetaTrader gave no clear answer, and mtdata did not find the order. It may still be carried out, so look at your positions and orders before you send it again. |
| `partially_filled` | Only a part was filled. `error` says whether the rest is cancelled or still waiting. Do not send the full volume again. |
| `order_queued` | The broker has taken the order, but not filled it yet. `trade_get_pending` lists it, and `wait_event` with `order_filled` and its `order_ticket` waits for the fill. |
| `protection_not_applied`, `protection_not_verified` | The position did not get its stop or target, or a pending order not its stop. `error` says whether mtdata has closed or cancelled it again. |
| `position_levels_lost` | The order added to a position on a netting account, and the position has lost its stop or target. Set them at once. |
| `opened_instead_of_reduced` | On a netting account, the position that your order should make smaller was already smaller or gone when the order arrived, for example because its stop was hit. The order has opened a new position without a stop. Close it, or give it a stop. |
| `price_moved_beyond_deviation` | The price moved further than you allow before the broker filled the order. Nothing was bought or sold. |
| `position_changed` | On a netting account, the position changed while the broker asked for a new price, so the order would have done something else, such as opening a new position instead of closing the old one. Or another program kept changing a position that your order would have added to. Nothing was bought or sold. |
| `fill_volume_unverified` | The broker has accepted the order without a clear volume, and mtdata did not find it. Look at your positions before you send it again. |
| `order_not_sent` | The order did not leave your computer. |
| `account_changed` | [Another account is logged in](#if-another-account-is-logged-in) in MetaTrader. If `order_sent=true`, that happened during the call: its requests went to the first account, so look there what has become of them. |
| `cancelled_before_send` | The call was cancelled, or had to wait for more than 30 seconds. Nothing was sent. |

Other codes with `order_accepted=false` are refusals of the broker, for example
`market_closed` or `not_enough_money`. `retryable=true` means that the same order can
work a moment later.

### Slippage

Without `--deviation`, an order allows twice the current spread, and at least 20
points. The limit counts from the quote before the order, also if the broker asks for
a new price in between. A close without `--deviation` allows as much, but counts from the
newest quote each time, because getting out matters more than the price. A configured
[`MTDATA_TRADE_SAFETY_MAX_DEVIATION`](ENV_VARS.md#trade-guardrails) caps it. `deviation` in the
preview shows how many points are allowed. Many brokers fill at their own price, whatever you
allow ("market execution"). For their symbols the field is missing, and the preview says so if
you set `--deviation`.

After an order, `slippage_points` says how much worse the price was than the quote that you
saw; below zero it was better.

### When a pending order ends

Without `--expiration`, or with `GTC` ("good till cancelled"), an order waits until it
is filled or cancelled. `DAY` ends it with the trading day. You can also give a
duration such as `"2 hours"`, a time with its zone such as `2027-01-15T18:00Z` (`Z` means
UTC) or `2027-01-15T18:00-06:00`, UTC epoch seconds, or a date or month, which means its
end. As in [all commands](CLI.md#date-inputs), slashes put the month first and dots the
day: `05.01.2027` is 5 January.

**A time or date without a zone** counts on the clock of `CLIENT_TZ` from your settings. The
answer then shows the end in UTC, and the warning `expiration_without_zone` names the clock.
If `CLIENT_TZ` is not set, the command line takes the clock of your computer. Over MCP and the
Web API, such an order is refused, because nobody could tell whether an assistant meant UTC
or your time: with the wrong one, the order could still be filled hours after the end that
you wanted. The error shows how to write it. Brokers that end orders only with a date have
days of their own, so a date needs no zone there.

Brokers end orders at full minutes, at least one minute ahead. So mtdata rounds the end
up: `"2 hours"`, asked for at 14:00:20, lasts until 16:01. In the answer, as in
`trade_get_pending`, `expiration` is the real end in UTC, for `DAY` the midnight at which the
broker's day ends. The preview and `--detail full` show the same on the clock of the broker,
in `expiration_broker_time`. If your time is too soon, the error names the earliest one.

mtdata refuses times in the past and expirations that the broker does not allow for
the symbol, and then names those that it allows. A broker that takes only orders for
the day gets them without `--expiration`, too, and the answer says so. Some brokers
end orders only with a date. The day then ends on the broker's clock, not on yours.

### Accounts with several positions per symbol

On a hedging account, which most forex brokers offer, each order opens a position of its
own. A `SELL` does not close a `BUY`: you would hold both, and pay the spread twice. The
warning `opposite_position` names the position on the other side. Close it with
[`trade_close`](#trade_close).

### Accounts with one position per symbol

On a netting account, all orders for a symbol go into one position, with one stop and
one target. MetaTrader gives it those of the latest order, and none if that order has
none. Therefore:

- An order that **adds** to a position or **reduces** it keeps its stop and target.
  Leave out `--stop-loss` and `--take-profit`, or the order is refused. Move them with
  `trade_modify`.
- An order that is larger than an opposite position turns it round. It needs a stop of
  its own.
- A pending order brings its own stop and target when it is filled. The preview warns
  that they replace those of the position.

`position_effect` says whether an order opens, increases, reduces, or reverses the
position. The preview also names its volume afterwards, in `position_volume_after`.
If another program trades the symbol at the same moment, the warning
`position_volume_differs` names the volume that the position really has. If your order
meets an opposite position that was opened only a moment before, it makes that one
smaller instead of opening one of its own: the warning `reduced_instead_of_opened`.

### Order types

`order_type` accepts these **canonical strings** (case-insensitive; `-` or space becomes `_`):

`BUY`, `SELL`, `BUY_LIMIT`, `BUY_STOP`, `BUY_STOP_LIMIT`, `SELL_LIMIT`,
`SELL_STOP`, `SELL_STOP_LIMIT`

MT5 numeric constants and `ORDER_TYPE_*` names are **rejected** as input — they
only appear when *reading* existing orders/positions. Market orders use
`BUY`/`SELL` (no `--price`). Every pending order requires `--price`. For a
stop-limit order, `--price` is the stop trigger and `--stop-limit-price` is the
limit leg activated after the trigger. A buy stop-limit's limit price must be at
or below its trigger; a sell stop-limit's limit price must be at or above it.

Once the trigger is reached, the broker turns the order into a plain limit order with the
same ticket. `BUY_STOP_LIMIT` becomes `BUY_LIMIT` in `trade_get_pending` and in the history,
the trigger price is gone, and `placed_time` is the time of the trigger. The order is still
there, so do not place it again. From then on, `--price` moves the limit.

```bash
# Trigger above the ask, then activate a buy limit at or below that trigger
mtdata-cli trade_place EURUSD --volume 0.10 --order-type BUY_STOP_LIMIT --price 1.1050 --stop-limit-price 1.1045 --stop-loss 1.1000 --take-profit 1.1150 --dry-run true
```

---

## `trade_modify`

Changes the stop, the target, the price, or the end of a position or pending order, by its
ticket. What you leave out stays as it is.

```bash
mtdata-cli trade_get_open --json

# What would a tighter stop change?
mtdata-cli trade_modify --ticket 123456789 --stop-loss 1.0860 --dry-run true

# Move it
mtdata-cli trade_modify --ticket 123456789 --stop-loss 1.0860 --dry-run false
```

| Flag | Default | Notes |
|------|---------|-------|
| `ticket` | — | **Required** |
| `--stop-loss`, `--take-profit` | — | New prices. `0` is refused, so that no typing error removes a stop |
| `--clear-stop-loss`, `--clear-take-profit` | `false` | Set `true` to remove the stop or the target |
| `--price` | — | New price of a pending order |
| `--stop-limit-price` | — | New limit leg of a stop-limit order |
| `--expiration` | — | New end of a pending order, [as for `trade_place`](#when-a-pending-order-ends); `GTC` removes it |
| `--idempotency-key` | — | The same as for `trade_place` |
| `--dry-run` | `true` | Set `false` explicitly for a live change |
| `--detail` | `compact` | `full` adds the reply of the broker, such as `retcode` |

At least one new value is needed. If the position or order has all of them already, nothing
is sent, and the answer says `no_change=true`. The comment of a ticket cannot be changed
here; give one when you place the order. Only [closing a part](#trade_close) of a position
can give the rest another one.

**What the answer shows.** Preview and live answer have the old and the new value of
everything that changes, for example `previous_stop_loss` and `new_stop_loss`.

- `stop_change` is `tightened`, `widened`, `added`, or `removed`. It is missing if the stop
  limits the loss as before.
- `risk_to_stop` is the money that can be lost up to the stop, before and after the change,
  also as a share of your equity. For a position it counts from the present price, for a
  pending order from its entry.
- `result_at_stop` is what a position brings in all if its stop is hit, counted from the
  price at which it was opened, without swap and commission. Zero is break-even. If the price
  jumps over the stop, it can still be worse.
- The warnings `stop_widened` and `stop_removed` tell you that more can be lost than before.
  A single wrong digit can move a stop far away, so look twice.
- If a price does not fit the steps of the symbol, mtdata sends the nearest one, and the
  warning `price_rounded` names both.

**What became of a live change.** The terminal follows the broker with a short delay, so
mtdata looks for the new values for up to a second:

- `verification_status=verified`: the terminal shows them. If the broker has set other
  values than you wanted, `broker_adjusted=true`, and yours are in `requested_stop_loss`
  and the like.
- `verification_status=pending`: the broker has accepted the change, but the terminal does
  not show it yet. Do not send it again; look at `trade_get_open` in a moment.
- `error_code=order_send_ambiguous`: the reply of the broker got lost, and the change is not
  visible. It may still be carried out.

If there is nothing to change any more, `error_code` says why: `position_closed` (for
example at its stop, with the time), `order_already_filled` (the order has become a
position; the answer shows its stop), or `order_gone`. `ticket_not_found` means that the
terminal knows no such ticket, also not from the past.

**At the moment of a fill or a stop.** The broker needs a quarter to half a second to fill
an order, or to close a position at its stop or target, and takes no change in that time.
mtdata looks for up to a second how it ends. If the market has reached a price that you do
not change, nothing is sent, and `error_code` says so at once: `order_being_filled`,
`order_being_triggered` (a stop-limit order), or `position_being_closed`. Look at the
position or order again in a moment.

**When somebody else changes the same ticket.** Each request sets all values of a ticket,
not only the one that you name. So mtdata reads the ticket again right before the request,
and keeps what others have set by then. Three answers tell of a change that was even
closer to yours:

- The warning `changed_by_others`: yours is in place, and somebody has changed another value.
- `error_code=change_overwritten`: the other program has put back the old value, so yours is
  lost. The answer shows what the ticket has now. Send yours again if you still want it.
- `error_code=order_changed`: a stop-limit order has reached its trigger, and its price is its
  limit from then on. If your change came at just that moment, the limit can stand at the old
  trigger; `remediation` has the command that puts it back.

If MetaTrader does not hand out its positions or orders, mtdata reads them two more
times and then answers `positions_snapshot_unavailable` or `orders_snapshot_unavailable`.
That says nothing about your trade: it may well be open.

**Which changes your [guardrails](#account-guardrails) stop.** Moving a stop closer, giving a
position or order its first stop, or setting the target of a position always works. These changes
have to respect the limits:

- A stop that is further away than before, or gone. The caps for the volume do not count, because
  the volume stays.
- A pending order with another price, limit leg, or end. The next quote may fill it, so it counts
  like a new order: with trading switched off, a blocked symbol, or too much open loss, you can only
  cancel it. If the change lowers the loss at the stop, the limits on lots and risk do not stop it.
- Any change that leaves a pending order without a stop. It minds the kill switch and the lists of
  symbols.

---

## `trade_close`

Closes positions, and cancels pending orders only if you ask for it with `--target`. It
never turns to the other kind by itself.

```bash
# What would closing half of this position bring?
mtdata-cli trade_close --ticket 123456789 --volume 0.05 --dry-run true

# Close it
mtdata-cli trade_close --ticket 123456789 --dry-run false

# Cancel one pending order
mtdata-cli trade_close --ticket 987654321 --target pending --dry-run false

# Preview closing only long EURUSD positions
mtdata-cli trade_close --symbol EURUSD --side BUY --dry-run true

# Cancel all orders and close all positions of one strategy
mtdata-cli trade_close --magic 3001 --target all_exposure --confirm-close-all true --dry-run false
```

| Flag | Default | Notes |
|------|---------|-------|
| `--ticket` | — | One position, or one order with `--target pending` |
| `--target` | `positions` | `positions`, `pending` (orders), or `all_exposure` for both, without a ticket |
| `--volume` | all | Lots to close, only together with `--ticket` |
| `--symbol`, `--side`, `--magic` | — | Which positions and orders. `--side` is `BUY`/`LONG` or `SELL`/`SHORT` and only counts for positions |
| `--close-all` | `false` | The whole account |
| `--confirm-close-all` | `false` | **Required** for every live request without a ticket |
| `--pnl-filter` | `all` | Only positions in `profit` or in `loss`, with swap included |
| `--close-priority` | — | What goes first: `loss_first`, `profit_first` (both with swap), or `largest_first` by the money in the position |
| `--deviation` | twice the spread, at least 20 | How many points the price may be worse than the quote ([more](#slippage)) |
| `--comment` | `mtdata close`, or that of the position if you close a part | At most 29 characters. After a partial close, the rest of the position has this comment |
| `--idempotency-key` | — | The same as for `trade_place` |
| `--dry-run` | `true` | Set `false` explicitly for a live close |
| `--detail` | `compact` | `full` adds the replies of the broker, the slippage, and the numbers of orders and deals |

**What is checked before a close.** Less than before a new order, because getting out must
not fail over a detail:

- The age of the quote is no obstacle. After ten seconds without a new one you get the
  warning `quote_stale`, and the broker fills at its own current price.
- Only the side that the close needs has to have a price, the bid for a long position and
  the ask for a short one, and the ask must not lie below the bid. Brokers with market or
  exchange execution need no price at all.
- While the market is known to be closed, for example at the weekend, the preview is
  blocked. A live close is sent all the same, because the broker knows its hours best.
- With `--volume`, the part has to be a volume that the broker allows. What stays open may
  be less than the smallest one. The warning `rest_below_smallest_volume` then says that you
  can only close it all at once. The largest volume of one order is no limit: a larger
  position is closed in several orders, and `orders_needed` in the preview says how many.

**The comment of the rest.** MetaTrader gives what stays open the comment of the closing
order. So mtdata closes a part with the comment of the position itself, and everybody who
looks for the position by its comment still finds it. If you give one of your own, the
warning `position_comment_changed` names the new and the old one.

**Trades of others.** Without `--magic`, a symbol or the whole account includes the trades
that other programs, or you by hand, have opened. The warning `other_magic_numbers` and the
table `by_magic` show them, in the preview and afterwards.

**Orders that go on waiting.** Without a ticket, a close of positions leaves matching pending
orders alone, and they can open positions again. The warning `orders_still_waiting` says how
many there are, except with `--pnl-filter`.

### What became of a live close

`success=true` means that nothing is open any more of what you wanted to close. A position
that was opened while a close of several was running stays open, because you have not
confirmed to close it; the warning `opened_meanwhile` names it. `result` says for each
position or order:

| `result` | What happened |
|----------|---------------|
| `closed`, `cancelled` | Done. Nothing of it is open or waiting any more. |
| `reduced` | Done: the part that you named is closed. `closed_volume` is how much, `position_volume_left` what is still open. |
| `already_closed`, `already_gone` | Something else has closed or cancelled it. For a position, `closed_by` says what: `stop_loss`, `take_profit`, `stop_out`, `manual` (by hand), or `expert` (a program, also mtdata itself), with the `price`, `net_pnl`, and `closed_at` of this last close. |
| `partly_closed` | The market, or the broker, took only a part, or an order added to the position meanwhile. `unfilled_volume` is what is missing. |
| `not_closed`, `not_cancelled` | `error` names the reason, for example that the market is closed. |
| `filled` | The order became a position before it could be cancelled. |
| `queued`, `unknown` | The broker has not confirmed it, or only a part of it, and MetaTrader still lists it. It may still be carried out, so look before you send it again. |
| `skipped` | Since it was chosen, it does not fit `--pnl-filter` any more, so it stays open. |

After each run mtdata reads the lists of the terminal again, for up to a second and a half,
so a lost reply is usually no open question. If the broker is only busy (too many requests,
no quotes for a moment, a request still being processed, or an order or stop that it is
carrying out right now), mtdata tries again up to four times, with pauses of 0.25 to 2
seconds. It never repeats a request whose outcome is unknown. If automatic trading is
switched off, it stops after the first answer.

If somebody else closes a part of the position at the same moment, a full close goes on with
what is left. A close of a part sends nothing more and answers `position_changed` with the
volume that is there now, so that you can decide again.

`net_pnl` is what the closing deals brought: `profit`, `swap`, `commission`, and `fee`
together. The commission for opening the position is not in it; `trade_journal_analyze`
includes it. After a close of several, the `net_pnl` at the top counts only what this call
has closed, not the rows with `already_closed`. If the terminal does not show the deals yet,
these fields are empty.

If a request without a ticket did not work for all, `error` says how far it got,
`partial_failure` is true if at least something was closed, and `positions_left` or
`pending_orders_left` name the tickets.

**If a ticket is not what you think,** nothing is sent, and `error_code` tells why:
`ticket_changed` (after a reversal on a netting account, or when a broker opens a position
again to charge swaps, it has another ticket, which the error names),
`ticket_is_pending_order`, `order_already_filled`, `order_gone` (it was a pending order and
is cancelled), or `ticket_not_in_scope`. A ticket that was closed earlier gives
`success=true` with `no_action=true`, and the answer says what closed it, when, at which
price, and with which result.

**Everything at once.** `--target all_exposure` cancels the pending orders first and closes
the positions afterwards, so that an order which is filled in between is closed, too. Then
mtdata reads both lists once more, and only this last look decides: `success=true` means that
nothing in your scope is open or waiting any more. `closed_positions` and
`cancelled_pending_orders` list what was done. If MetaTrader does not hand out one of the two
lists, mtdata deals with the other one all the same, and `success` stays false. With `--side`,
an order that is filled on the other side stays open as a position, and a warning names it. On
a netting account a stop order can protect a position. It is gone a moment before the position
is closed.

---

## If another account is logged in

mtdata trades on the account that is logged in to MetaTrader. If you change that by hand, say from
demo to real, while an assistant or a server still runs, it notices with its next call:

- **Live requests are refused** with `error_code=account_changed`, until a preview or
  `trade_account_info` has shown the new account. Only the close of a single ticket and a closer stop
  go out at once, because a ticket belongs to one account. An order that is on its way at that moment
  is not sent.
- **`account` names it** in each preview and each live answer of `trade_place`, `trade_modify`, and
  `trade_close`: its kind and server, never its number. Compare it with the account that you mean. In
  a server that several assistants share, the preview of one of them counts for all.
- **A `wait_event`** that watches orders or positions ends with `account_changed`. It says nothing
  about your positions on the first account.
- **The log** of the server has a warning with both accounts.

Each single command is a new program that remembers nothing, so look at `account` in its preview.

**Work on one account only.** Set `MT5_LOGIN` and `MT5_SERVER`, but no password. On any other
account, mtdata then refuses everything that reads or changes it, and never logs in by itself
([more](ENV_VARS.md#mt5-connection)).

---

## Account guardrails

Guardrails are optional pre-trade controls that reject risky orders **before** they reach MT5. Each limit counts as soon as its variable is set; there is nothing else to switch on. `trade_account_info` lists the limits that count in `guardrail_rules`, for example `max_risk_pct_of_equity` for `MTDATA_TRADE_MAX_RISK_PCT_OF_EQUITY`. If that list is empty, nothing is limited. They apply on demo accounts by default; set `MTDATA_TRADE_GUARDRAILS_IGNORE_ON_DEMO=true` only when you intentionally want demo to skip those caps. The kill switch counts there all the same.

Guardrails span several layers:

| Layer | Rejects when… | Key variables |
|-------|---------------|---------------|
| Kill switch | [Trading is switched off](#switch-trading-off) | `MTDATA_TRADING_ENABLED=0` |
| Symbol rules | Symbol is blocked or not allowlisted | `MTDATA_TRADE_ALLOWED_SYMBOLS`, `MTDATA_TRADE_BLOCKED_SYMBOLS` |
| Volume caps | Order volume exceeds a global or per-symbol cap | `MTDATA_TRADE_MAX_VOLUME`, `MTDATA_TRADE_MAX_VOLUME_BY_SYMBOL` |
| Safety policy | Missing SL, excessive deviation, or non-reducing order | `MTDATA_TRADE_SAFETY_REQUIRE_STOP_LOSS`, `MTDATA_TRADE_SAFETY_MAX_DEVIATION`, `MTDATA_TRADE_SAFETY_REDUCE_ONLY` |
| Account risk | Margin level too low with the new order, floating loss or exposure too high | `MTDATA_TRADE_MIN_MARGIN_LEVEL_PCT`, `MTDATA_TRADE_MAX_FLOATING_LOSS`, `MTDATA_TRADE_MAX_TOTAL_EXPOSURE_LOTS` |
| Wallet risk | Post-trade risk exceeds a % of equity/balance/free margin | `MTDATA_TRADE_MAX_RISK_PCT_OF_EQUITY`, `MTDATA_TRADE_MAX_RISK_PCT_OF_BALANCE`, `MTDATA_TRADE_MAX_RISK_PCT_OF_FREE_MARGIN` |

> **Note:** A per-symbol volume map (`MTDATA_TRADE_MAX_VOLUME_BY_SYMBOL`) also acts as an allowlist — a symbol missing from the map is rejected. Exposure and wallet-risk caps include both open positions and pending orders. Wallet-risk caps fail closed when any position or pending order lacks a quantifiable stop-loss or valid broker tick metadata.

**Getting out is always possible.** `trade_close` minds no limit. On an account with
[one position per symbol](#accounts-with-one-position-per-symbol), a market order that
only makes a position smaller passes, too, however far the account is beyond its limits.
Only the kill switch, the rules for symbols, and the volume caps count for it.

**Pending orders on such an account** can be filled when the position is gone, for example
because its stop was hit. The limits therefore count the worse case: a sell limit against
a long position can open a short one, with a loss up to its own stop. An order that adds
to the position moves the stop of the whole position when it is filled. So as long as it
waits, all lots count at its stop, if that is farther away than their own. To take a profit
without such an order, give the position a target with `trade_modify`.

One case can cost more than the limits say: a sell stop below the stop of a long position,
or a buy stop above that of a short one. Only the larger of the two losses counts, but both
can come one after the other, first that of the position and then that of the order.

**Reduce-only** (`MTDATA_TRADE_SAFETY_REDUCE_ONLY`) allows only orders that make a position
smaller. A pending order counts together with those that wait already: against 1.0 lot, a
sell limit for 0.6 lots leaves room for 0.4 more. A market order may close all of it, and
the warning `waiting_orders_exceed_position` names orders that would then open a new
position. On hedging accounts, `trade_place` cannot guarantee a reduction, so use
`trade_close` with a position ticket instead.

See [ENV_VARS.md § Trade Guardrails](ENV_VARS.md#trade-guardrails) for every variable, defaults, formats, and a ready-to-copy `.env` block. A dry run names every rule that would stop the order. With `--detail full` it also has `guardrails_preview`, which says whether guardrails are on and what they decide. On a demo account where enforcement is ignored, `guardrails_enabled` is false, and `would_block_live` and `live_projection` there say what the configured rules would do on a real account.

**Several requests at once.** In one server, new orders and changes that add risk go one after
the other, each from its check until the terminal shows it, so that two of them cannot use the same
room below a limit. Closes and closer stops never wait for that. Several programs, such as two
assistants that each start a server of their own, do not wait for each other: if both send within
the same moment, the two orders together can exceed a limit on lots or risk. If these limits must
always hold, let only one program place orders on an account.

### Switch trading off

The quickest way to stop **all programs at once** is the button **Algo Trading** in MetaTrader. As
long as it is off, no program can send anything. That includes mtdata's closes, so close positions by
hand then.

`MTDATA_TRADING_ENABLED=0` in the [settings file](ENV_VARS.md#where-the-settings-come-from) stops
new orders by mtdata, and still lets it close positions and move stops closer. Servers that run
already notice it, and any other limit that you change there, before their next order.
`trade_account_info` shows in `guardrail_rules` what counts. Good to know:

- Variables that a program has got itself, for example in the `env` block of an MCP client, count more
  than the file. There is one exception: if you switch trading off in the file, that stops the running
  programs, too, whatever they were told.
- If the file cannot be read any more, new orders are blocked until it can. The error names the reason.
- **Orders that wait already stay at your broker** and can still be filled, with both switches. Cancel
  them, for example with `trade_close --close-all true --target pending`.

---

## Pre-trade validation & broker behavior

Even with guardrails off, mtdata checks each order before it goes out, in a preview and live:

- **Account** — trading is allowed in the terminal and by the broker, and the margin level is not critical. Reducing a netting position is allowed with a full margin, too.
- **Symbol** — the broker takes this direction (some symbols can only be bought, or only be closed), this order type, and this expiration, and its limits on the volume in one direction and on the number of pending orders are not used up.
- **Volume** — must be numeric, positive, finite, within the symbol's `volume_min`/`volume_max`, and aligned to `volume_step` (misaligned sizes are rejected with an aligned suggestion).
- **Quote** — bid and ask from the last 60 seconds, and not two clearly different quotes for the same moment. A pending order may go out while the market is closed; you get a warning then, because the broker may refuse it.
- **Pending price side** — `buy_limit` must not sit above the ask, `buy_stop` not below the ask, `sell_limit` not below the bid, `sell_stop` not above the bid. If your broker demands a smallest distance, it counts here, too. Otherwise a price exactly at the market is fine: a `buy_limit` at the ask is filled with the next quote, unless the price has risen by then. That caps your price, which `--deviation` cannot do where brokers fill at their own price.
- **Stop and target** — on the right side of the price, and at least the broker's minimum distance (`trade_stops_level`) away from it. The error names the nearest price that works. A target between bid and ask is refused, because it would close the trade with a loss.
- **A stop that protects nothing** — both levels are prices, not distances. A stop below a fifth of the price, or above five times the price, is refused with `stop_loss_too_far`, because most likely somebody has typed a distance. A target that far away gets the warning `take_profit_too_far`.
- **A stop inside the spread** — is allowed, but the next quotes can hit it. The warning `stop_within_spread` names both numbers.
- **Loss at the stop** — more than the equity of the account is refused, because the broker would close the position long before. Above 2% you get the warning `high_risk`.
- **Margin** — an order that needs more than the free margin is refused. A warning tells if the margin level would become dangerous.
- **Filling mode** — mtdata resolves a broker-compatible filling mode for market fills and closes.

Changes of positions and orders follow the same rules for prices, and for the loss at a stop that is new or further away. In addition the broker freezes them while the market is within `trade_freeze_level` points of their present stop, target, or entry price.

The preview of a market order also warns if the spread is more than five times its usual width of the last day.

The market moves on after a preview, and the broker has the last word — another reason to keep position sizes small when first going live.

---

## Live-trade checklist

1. Confirm the account: `mtdata-cli trade_account_info --json` (`account_type` and `server`). Each preview names it again in `account`.
2. Snapshot context: `mtdata-cli trade_session_context EURUSD --json`.
3. Configure guardrails in `.env` (allowlist, volume caps, risk %), and check with `trade_account_info` that `guardrail_rules` names all of them. An installed package needs to [find that file](ENV_VARS.md#where-the-settings-come-from).
4. Preview: run the order with `--dry-run true`; inspect `preview_ok`, `blockers`, `warnings`, `candidate_risk`, and `margin_level_after_pct`.
5. Go live with a **small** size and `--dry-run false`.
6. Verify: `mtdata-cli trade_get_open --json`, then manage with `trade_modify` / `trade_close`.

---

## Account and journal (read-only)

Look at the account **without** placing an order. None of these send
`trade_place` / `trade_modify` / `trade_close`.

| Question | Tool |
|----------|------|
| Which account is logged in? Balance, equity, margin? | `trade_account_info` |
| What is open right now? | `trade_get_open` |
| What is waiting as a pending order? | `trade_get_pending` |
| What filled recently? | `trade_history` |
| How did closed trades perform? | `trade_journal_analyze` |
| Session + quote + exposure in one bundle | `trade_session_context` |

`trade_account_info` compact output keeps the two distinct gates without their
derivable aliases.
`execution_ready` is terminal/account enablement only
(`execution_ready_scope=account_and_terminal_enablement`); it does **not**
include margin policy. The canonical `new_exposure_allowed` combines broker
permission, non-critical margin, strict execution readiness, and mtdata's own
switch `MTDATA_TRADING_ENABLED`. Use it before
adding risk. Full detail retains the component aliases and basis diagnostics.

**How close is a [margin call](GLOSSARY.md#margin-and-leverage)?** If the margin level falls to
`stop_out_level_pct`, your broker closes positions. `loss_to_stop_out` is the money that you
can still lose until then, also as a share of your equity. `account_risk_status` is `critical`
up to 120% and `stressed` up to 150%, or earlier if your broker calls for margin above 100% or
leaves open profit out of your free margin. mtdata opens nothing while it is critical. `normal`
says nothing about how fast the level can fall: with a leverage of 1:500, a level of 155% reached
a stop-out at 50% within five days in 80 of 100 tries on past prices of EURUSD, and with 1:100
in 22. `margin_mode` is `netting` if each symbol has one position, and `hedging` otherwise.

`trade_session_context` shows one symbol: its quote, your positions and orders in
it, and in `trade_ready` whether you could open something now. If not,
`blockers` name the reasons, for example `market_closed_weekend`,
`symbol_close_only`, `symbol_blocked` (by your own settings), or
`trading_disabled` (by the kill switch). A limit that refuses even the smallest order by
now has its name from `guardrail_rules`, such as `max_floating_loss`,
`max_total_exposure_lots`, `min_margin_level_pct`, or `safety_reduce_only`. Limits on the
risk are not among them, because they depend on the stop. `allowed_direction` is what the
broker allows for this symbol: `both`, `long`, `short`, `close_only`, or `none`. `max_volume` is
the largest order that your settings allow, if they set a limit. `state` sums up what
you have in the symbol: `flat`, `open_position`, `pending_only`, `mixed`, or `unknown` if
MetaTrader does not hand out the positions or orders. A position or order without a stop
shows `sl: null`. Of more than 50 positions or orders, only the newest 50 are listed, and a
warning says so. "Ready" says nothing about the risk of a trade; `trade_risk_analyze` does.

Compact execution-quality results keep metrics,
coverage gaps, low-sample warnings, and other exceptions, but omit static unit
legends and repeated sample prose.

```bash
mtdata-cli trade_account_info --json
mtdata-cli trade_get_open --json
mtdata-cli trade_get_pending --json
mtdata-cli trade_history --history-kind deals --minutes-back 10080 --json
mtdata-cli trade_journal_analyze --json
mtdata-cli trade_journal_analyze --magic 3001 --minutes-back 10080 --json
mtdata-cli trade_session_context EURUSD --json
```

`trade_get_open` lists your positions in the order in which they were opened.
`open_time` says when that was, and `last_volume_change` when a part was closed or
added later, if ever. `net_profit` is the floating profit with swap.
`protection_warning` comes first and names the positions without a stop loss, ten of
them at most. `protection_summary` counts those without a stop or a target. Both cover all
pages and not only the first. A row describes the quote only if it is not good for an
order, for example because it is old. If a broker gives a position another ticket, the
row also has the number that stays, `position_identifier`; `trade_history` calls it
`position_ticket`. `--detail full` shows all columns.

### History and journal

`trade_history` lists single deals, the last 7 days unless you name a period. Each opening and
each closing is a row with its `profit`, `commission`, `swap`, and `fee`, and `net_pnl` is their
sum. With `--position-ticket`, `--order-ticket`, or `--deal-ticket` and no period, it finds a
trade of any age. `--start "broker day"` begins at the last midnight on the clock of your broker,
from which daily loss limits usually count; `period_start` shows when that was. The journal takes
it, too.

`--history-kind orders` lists orders instead, those that ended last first. An order that is still
waiting is in `trade_get_pending`: the history has only orders that have ended. MetaTrader keeps
no price for market orders, so look up their deals for what you have paid. `--symbol` also finds symbols that your broker no longer lists, such as a past
future. The command returns 20 rows by default (max 500 per page). If more rows exist, pass its opaque
`pagination.next_cursor` back as `--cursor` with the same filters and time
controls. Cursor pages retain the first page's exact UTC bounds and expire
after one hour, preventing a moving relative window from skipping records.
`exit_trigger` says what closed a position: `SL`, `TP`, `SO` (a stop-out, because margin ran
out), `manual`, `expert` (a program, such as mtdata), or something rarer, such as `split`.
Deals that are no trades, such as a deposit or a daily commission, say so in `deal_type`.
`--detail summary` shows no rows, but the sum of all trades, and in `non_trade_amounts` the sums
of the other deals.

`trade_journal_analyze` shows what your closed positions brought in the last 30 days, or in the
period that you name:

- `net_pnl`, `gross_profit`, `gross_loss`, and `profit_factor` add up the closing deals of the
  period, with their share of the costs of opening.
- `win_rate_pct`, `avg_win`, `avg_loss`, and `expectancy` (the average result) count whole
  positions, from opening to closing. A position that you closed in three parts is one trade, and
  a part that you closed before the period belongs to it. MetaTrader's own report counts three
  trades, so its win rate can differ.
- `consecutive_losses` counts the positions that lost money since the last one that did not. It
  sees only the period that you name: with `--start "broker day"`, a loss before midnight is
  missing.
- If only a part of a position is closed, the part is in the sums, but not in the averages.
  `partly_closed_positions` says how many there are.
- `win_rate_pct_range` and `expectancy_range` show how much chance may have changed these
  numbers. In 95 of 100 cases, the true value lies in the range.
- `assessment` says in one sentence whether luck alone explains the result. It needs at least
  five positions with a loss and five with a profit: before that, nobody can tell how large
  they get.
- `--detail standard`, `summary`, and `full` add tables by symbol, side, and reason of closing.
  If parts of a position were closed for different reasons, it counts as one position for the
  last of them, and each deal for its own. Look at ten groups, and in 40 of 100 cases at least
  one of them looks good or bad by luck alone. `breakdowns_note` says it for your number of groups.

The costs of opening are looked up, also if you opened the position before the period. If
MetaTrader no longer has that deal, `entry_cost_coverage` and a warning say so. Some brokers book
commission, interest, dividends, or taxes in deals of their own, for the whole account:
`other_charges` lists them, and `net_pnl_after_charges` includes them. If you select a symbol, a
side, or a strategy, a warning names them instead, because nothing says to which trades they
belong. Deposits and withdrawals never count as a result.

**Several strategies on one account:** `--magic` selects one of them in both commands. A deal
counts for the strategy that opened its position, and `magic` shows its number. If you closed the
position by hand, the closing deal itself has the number `0`, which then stands in `deal_magic`.

**Do not paste journal averages into Kelly sizing.**
`trade_journal_analyze` reports profit and loss in account currency per position.
[Kelly](GLOSSARY.md#kelly-criterion) needs a win rate and average win/loss that
are normalized to a consistent stake (for example R-multiples). Build those
inputs on purpose; see [TRADING_RISK.md](TRADING_RISK.md).

**Dense terms:** [Balance / equity / free margin](GLOSSARY.md#balance-equity-and-free-margin) · [Margin](GLOSSARY.md#margin-and-leverage) · [Magic number](GLOSSARY.md#magic-number)

---

## See Also

- [CLI.md § Trading](CLI.md#trading) — Command list and execution controls
- [ENV_VARS.md § Trade Guardrails](ENV_VARS.md#trade-guardrails) — Full guardrail variable reference
- [TRADING_RISK.md](TRADING_RISK.md) — Position sizing, VaR/CVaR, and stress tests
- [SAMPLE-TRADE-ADVANCED.md](SAMPLE-TRADE-ADVANCED.md) — An end-to-end analysis-to-execution workflow
- [Account terms](GLOSSARY.md#balance-equity-and-free-margin)
- [OUTPUT.md](OUTPUT.md) — Response envelope and error codes

Quote reconciliation can supply a current analysis price while the raw submission tick remains unsafe. `usable_for_live_trading` also requires the raw tick to pass the order submission freshness policy; `send_path_tick_fresh=false` explains that veto. The broker clock tolerance and order submission checks are unchanged.

`trade_session_context` evaluates quote age and readiness at `assembled_at`, preserves `quote_observed_at`, and reports `snapshot_span_seconds`. Account and position data are collected over that interval, so the result is a consolidated snapshot rather than an atomic market observation.
