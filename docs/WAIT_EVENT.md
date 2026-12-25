# Wait for a boundary, duration, or event

**Audience:** User

Sometimes a script or assistant should **pause** until something happens —
the current hour closes, or an order fills — instead of polling forever by
hand. `wait_event` does that pause for you.

It **blocks** until it finishes or times out. That is useful in the CLI or a
Model Context Protocol (MCP) session. It is a poor fit for the Web UI Tools
runner, which has no progress bar for a long wait.

**Dense terms:** [MCP](GLOSSARY.md#mcp-model-context-protocol) · [Timeframe](GLOSSARY.md#timeframe-and-candles-bars) · [Pending vs market order](GLOSSARY.md#market-vs-pending-orders)

**Related:** [CLI](CLI.md) · [Market discovery](MARKET.md) · [Trading safety](TRADING_SAFETY.md) · [Web UI](WEBUI.md)

---

## Pick a wait target

Choose exactly one wait horizon:

- `--timeframe` stops at the next candle boundary (for example, the next H1
  close), or earlier when an explicit watcher matches.
- `--max-wait-seconds` stops after that duration, or earlier when an explicit
  watcher matches.

Do not combine or omit both options. There is no default public horizon.
`end_on` belongs only to timeframe mode.

A wait for a candle alone sleeps until its end. With watchers, mtdata looks twice a
second. A duration can be a day at most, because a client that has gone away holds
a place on the server until its wait ends. Candles have no such limit.

Intraday boundaries are calculated on the configured broker-server candle
grid and then converted to UTC. This matters for frames such as H4 when broker
midnight is not UTC midnight. An IANA `MT5_SERVER_TZ` also keeps those
boundaries aligned when the broker zone changes daylight-saving offset.

---

## Example 1 — wait for the next H1 close

```powershell
mtdata-cli wait_event EURUSD --timeframe H1 --watch-for '[]' --json
```

The explicit empty watch list makes this a candle-boundary-only wait, so the
next research step runs on a *completed* hour rather than returning early for
a market or account event.

The answer has `status=boundary_reached`, the time of the close (`boundary_utc`),
and the finished candle in `closed_candle`: its prices, the number of ticks, and how
far it moved in percent. mtdata reads the candle only when a quote shows that the
broker's clock has passed the close, too, or ten seconds later if nothing is quoted.
So it is really finished, even if the PC clock is a few seconds fast. If the candle
is missing, `candle_failures` says why: MetaTrader had not loaded it yet, or the
symbol was not quoted in that time.

Omitting `--watch-for` waits for the candle, too. Without a symbol, no candle is
returned. If nothing is watched either, the wait goes by the clock of your PC and does
not need MetaTrader.

If the market of the symbol is closed until after the end of the wait, for example
on a weekend, the wait ends at once with `error_code=market_closed` and the time when
it opens again (`assumed_closure_end`). A wait that also watches orders or positions
goes on, because they can change meanwhile. A symbol that was quoted within the last
minute counts as open, whatever the usual trading hours say.

---

## Example 2 — wait up to 30 seconds for a fill

```powershell
mtdata-cli wait_event EURUSD --max-wait-seconds 30 --watch-for '[{"type":"order_filled","symbol":"EURUSD"}]' --json
```

If the order is filled, the answer says so once, with the numbers that matter:

```json
{"success": true, "status": "matched", "matched": true, "event": "order_filled",
 "symbol": "EURUSD", "event_time_utc": "2026-12-22T14:03:07.412Z", "order_ticket": 700,
 "position_ticket": 700, "side": "buy", "volume": 0.1, "price": 1.0852,
 "waited_seconds": 12.5, "bid": 1.0851, "ask": 1.0852}
```

`event_time_utc` is the time of the event at the broker. The news can reach the
terminal a moment later.

If nothing fills in 30 seconds, the command fails (`success=false`,
`error_code=wait_event_timeout`) and the CLI exits nonzero. Then look at your
positions and orders before you wait again: a wait reports only what happens after
its start, so whatever happens between two waits is told by neither of them. Only if
you name the ticket of an order or a position, the next wait says at once that it is
gone.

With `--timeframe` instead of `--max-wait-seconds`, the wait ends with the fill or
with the candle, whatever comes first. Both are a success. `matched` tells them
apart: it is `false` at the end of the candle, and `status` is `boundary_reached`.
If an order or position changes in the second or two in which the finished candle is
read, the answer has both: the event, and the `closed_candle`.

A duration wait with `--symbol` or `--symbols` needs at least one watcher. A watcher
may also name its own symbol.

To act only after the event, use `--max-wait-seconds` and join the commands with `&&`.
With `--timeframe`, the next command also runs when the candle has closed without the
event. In a [batch](CLI.md#deeper-detail-shell-batches-and-long-jobs), the next line runs
even if the wait has failed.

---

## Example 3 — pause for five seconds

```powershell
mtdata-cli wait_event --max-wait-seconds 5 --json
```

With no symbol and no `--watch-for`, this is a timer. It does not need MetaTrader and
ends with `status=completed`. A symbol without a watcher is refused, because it
would look like a wait for the market.

---

## Web UI warning

`wait_event` is omitted from the Web UI Tools runner. Use `mtdata-cli` or an
MCP assistant instead. See [WEBUI.md](WEBUI.md#do-not-run-these-from-the-browser).

---

## Watcher contract

`--watch-for` accepts event names or JSON objects with a `type`. `--end-on`
is only for candle-close boundaries and requires top-level `--timeframe`; it
cannot be used with `--max-wait-seconds`.

Account events (optional `symbol`, `magic`, `side=buy|sell`, and a ticket). Events of
orders take an `order_ticket`. Events of positions take a `position_ticket`, or the
`order_ticket` of the order that opens the position, which can still be waiting. If
neither they nor the wait have a symbol, the whole account counts:

| type | Extra required fields | Example |
|------|-----------------------|---------|
| `order_created`, `order_filled`, `order_cancelled` | none | `{"type":"order_filled","symbol":"EURUSD"}` |
| `position_opened`, `position_closed`, `position_reduced`, `tp_hit`, `sl_hit` | none | `{"type":"tp_hit","symbol":"EURUSD"}` |
| `pending_near_fill`, `stop_threat` | `distance` in price units | `{"type":"pending_near_fill","symbol":"EURUSD","distance":0.0005}` |

Market events (they need a symbol, their own or the one of the wait):

| type | Extra required fields | Example |
|------|-----------------------|---------|
| `price_change` | `threshold_mode` and `threshold_value` | `{"type":"price_change","direction":"up","threshold_mode":"fixed_pct","threshold_value":0.1}` |
| `volume_spike`, `tick_count_spike`, `spread_spike`, `range_expansion` | `threshold_value` | `{"type":"volume_spike","window":{"kind":"minutes","value":5},"threshold_value":2}` |
| `tick_count_drought` | none; `threshold_value` is 0.5 | `{"type":"tick_count_drought","threshold_value":0.5}` |
| `price_touch_level` | `level` in price units | `{"type":"price_touch_level","symbol":"EURUSD","level":1.0850,"tolerance":0.0002}` |
| `price_break_level` | `level`; optional `confirm_ticks` | `{"type":"price_break_level","symbol":"EURUSD","level":1.0850,"direction":"up","confirm_ticks":2}` |
| `price_enter_zone` | `lower` and `upper` in price units | `{"type":"price_enter_zone","symbol":"EURUSD","lower":1.0800,"upper":1.0850}` |

Boundary:

```powershell
mtdata-cli wait_event EURUSD --timeframe H1 --end-on '[{"type":"candle_close","timeframe":"H1"}]' --json
```

`direction` is `up`, `down`, or `either`, and `price_source` is `auto`, `bid`, `ask`,
`mid`, or `last`.

For a level or a zone, `auto` is the price that the candles are made of: the bid, or the
last trade for symbols of an exchange. Levels from charts, pivots, and support tools are
such prices. Use `ask` to learn when a buy order at this price would be filled. The
answer names the price that was used (`price_source`). For `pending_near_fill` and
`stop_threat`, `auto` is the side at which the order or the stop would be filled.
`last` is the price of the last trade. Forex and crypto brokers usually do not report
trades, and then `last` is refused, and so is `volume_spike` with `source=volume`.

- A level is touched when the price reaches it or jumps over it, or comes within
  `tolerance` of it.
- A level is broken when `confirm_ticks` prices in a row are beyond it by `tolerance` or
  more. The price has to come from the other side. If the level was broken before the
  wait began, the price has to go back first.
- Every tick counts, even if the price is back before the next look.

### What is unusual?

The first six market events compare the last `window` (five minutes if left out) with the
windows right before it. `baseline_window` says how far back they look: twelve windows if
left out. Both are given as `{"kind":"minutes","value":5}` or in `ticks`. What
`threshold_value` means depends on `threshold_mode`:

| threshold_mode | threshold_value |
|----------------|-----------------|
| `ratio_to_baseline` (the default, except for `price_change`) | how many times as much as usual, so above 1. Usual is the median of the windows before. For `tick_count_drought` it is a part, such as 0.5 |
| `zscore` | how many standard deviations above the mean, or below it for `tick_count_drought` |
| `fixed_pct` (only `price_change`) | the move in percent, however usual it is |

Twice the usual move is nothing special: in stored prices of ten symbols, `price_change`
reached a ratio of 2 in one of five minutes. Take a higher ratio, or `fixed_pct`, if you
want to be woken only now and then.

- What is unusual already when the wait begins counts again only after it was usual.
- After a pause, such as a weekend, a move is measured from the last price before it. So
  an opening gap counts.
- `volume_spike` counts ticks if the broker reports no traded volume, like most forex
  brokers. The answer says so (`volume_source`). Take a `window` of minutes then, because 50
  ticks are always 50 ticks.
- mtdata keeps at most 500,000 ticks of a symbol. If a busy symbol has more in the time
  that you want to compare, the wait ends with `wait_event_tick_retention_cap`. Then use a
  shorter window or `baseline_window`.

---

## Deeper detail

- Basket: pass `--symbols` (up to 12) *or* one `--symbol`, not both. The wait
  returns on the first match. At the end of a candle, `closed_candles` lists the
  candles, and `candle_failures` names closed markets and missing candles.
- If several events come together, the answer tells the one whose watcher comes first. So
  put the most important one first. `also` names the others with their tickets, for
  example two positions that were closed by the same tick. `--detail full` has all facts
  of each in `events`.
- If MetaTrader fails to answer for a moment, the wait goes on and the next look
  covers the gap. After ten seconds it gives up with
  `error_code=wait_event_read_failed` and says until when it has watched
  (`last_look_utc`).
- `accept_preexisting=true` also accepts what is true already: a price at the level, in
  the zone, or beyond the level in the `direction` you gave, a crossing of the last
  minute, an open position, a pending order, or the end of a ticket that you name. The
  default waits for something new.
- `stop_threat` and `pending_near_fill` always answer at once if the price is close
  already, because there may be no second warning before the stop is hit. So leave them
  out of the next wait after a warning, or take a smaller `distance`. It has to be large
  enough for you to act: with 0, the stop is hit before you hear of it.
- With a `position_ticket` or an `order_ticket`, these two need no symbol.
- If something was true already, `status` is `already_satisfied` instead of `matched`.
- `order_created` is a new pending order. Market orders do not count, and neither does the
  order with which MetaTrader closes a position at its stop or target.
- `order_filled` means that all of the order is filled. A pending order that closes or
  turns a position counts, too. A stop loss or a take profit does not: that is `sl_hit`
  or `tp_hit`. If `trade_place` has answered `order_queued`, wait for the number of that
  order instead of sending it again.
- `order_cancelled` also covers orders that have expired or were rejected, and market
  orders for which there was not enough volume (`partly_filled`). `state` says which, and
  `filled_volume` how much was filled before.
- If you name an `order_ticket` or a `position_ticket`, the wait also ends when this order
  or position cannot do it any more. For example, the order has expired, or the target has
  closed the position while you wait for its stop. That is a failure with
  `error_code=wait_event_order_ended` or `wait_event_position_ended`, and the answer says
  what has happened: the `state` of the order, or the `reason`, price, and profit of the
  close, and the time.
- The same answer comes at once if it had happened before the wait, however long ago: the
  order is filled or cancelled, the position is closed, or the one that you want to see
  opened is open already. With `accept_preexisting=true` that is a match if it is what you
  ask for. A ticket that never was is refused (`error_code=ticket_not_found`).
- If somebody logs in to another account in MetaTrader, a wait for orders or positions
  ends with `error_code=account_changed`. That says nothing about your positions, which
  [stay open on the first account](TRADING_SAFETY.md#if-another-account-is-logged-in).
- `position_opened` is a position that was not there when the wait began and is
  still open.
- `position_closed` means that nothing of the position is left. When only a part
  is closed, `position_reduced` says how much (`closed_volume`) and what is still
  open (`remaining_volume`).
- Without a ticket, a wait for `sl_hit` or `tp_hit` goes on if a position is closed in
  another way, for example by hand. Watch `position_closed` as well to learn of that.
- For positions, `side` is the side of the position: `sl_hit` with `side=buy`
  waits for the stop of a buy position, although a sale closes it. The answer
  calls it `position_side`.
- `reason` says what closed a position: `stop_loss`, `take_profit`, `stop_out`,
  `client` (by hand), `expert` (a program), and so on.
- Put candle-close boundaries in `end_on`, not in `watch_for`.
- `--detail full` adds what was asked, the lowest spread of the candle, and how fresh the
  quote is.
- `wait_event --help` repeats this contract, including complete JSON examples.
