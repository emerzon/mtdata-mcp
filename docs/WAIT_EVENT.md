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

Boundary-only waits do not poll: they sleep directly to the calculated boundary.
When explicit market or account watchers are present, the engine polls only as
needed to observe those events. Poll cadence remains internal. A timeframe wait
also has an internal safety budget of one timeframe plus a one-second safety
buffer.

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

A timeframe wait with no symbol and no extra watch list is a pure clock wait
(no candle payload), including on weekends. It returns `clock_boundary`, goes by
the clock of your PC, and does not infer a market session. With a symbol, the wait
goes by the broker's time, even if the PC clock is wrong, and includes a
best-effort closed-candle snapshot when the boundary hits. Omitting `--watch-for` waits only for that
candle boundary. If the market of the symbol is closed, for example on a weekend,
the wait ends at once with `market_closed` and the time when it opens again. A
symbol that was quoted within the last minute counts as open, whatever the usual
trading hours say.

---

## Example 2 — wait up to 30 seconds for a fill

```powershell
mtdata-cli wait_event EURUSD --max-wait-seconds 30 --watch-for '[{"type":"order_filled","symbol":"EURUSD"}]' --json
```

If nothing fills in 30 seconds, the command fails (`success=false`,
`error_code=wait_event_timeout`) and the CLI exits nonzero. The result includes
the requested and elapsed durations plus a retry hint. When the symbol's market
is closed — for example the FX weekend — the timeout also reports
`market_status=closed` and `assumed_closure_end`, and the remediation points at
reopen instead of asking you to wait longer.

Pass an explicit `--watch-for` when the wait should return early for an event,
as in the fill example above. A duration wait with a request-level `symbol` or
`symbols` requires a non-empty watch list. A watcher may instead carry its own
symbol.

To act only after the event, join the commands with `&&`. In a
[batch](CLI.md#deeper-detail-shell-batches-and-long-jobs) the next line runs even if the wait
has failed.

---

## Example 3 — pause for five seconds

```powershell
mtdata-cli wait_event --max-wait-seconds 5 --json
```

With no symbol and no `--watch-for`, duration mode is a timer. It does not
connect to MT5 or poll market/account state. It completes successfully with
`completion_reason=duration_elapsed`. Adding a symbol without a watcher is
rejected because it would look like a market wait while behaving as a timer.

---

## Web UI warning

`wait_event` is omitted from the Web UI Tools runner. Use `mtdata-cli` or an
MCP assistant instead. See [WEBUI.md](WEBUI.md#do-not-run-these-from-the-browser).

---

## Watcher contract

`--watch-for` accepts event names or JSON objects with a `type`. `--end-on`
is only for candle-close boundaries and requires top-level `--timeframe`; it
cannot be used with `--max-wait-seconds`.

Account events (optional `symbol`, `order_ticket`/`position_ticket`, `magic`,
`side=buy|sell`):

| type | Extra required fields | Example |
|------|-----------------------|---------|
| `order_created`, `order_filled`, `order_cancelled` | none | `{"type":"order_filled","symbol":"EURUSD"}` |
| `position_opened`, `position_closed`, `position_reduced`, `tp_hit`, `sl_hit` | none | `{"type":"tp_hit","symbol":"EURUSD"}` |
| `pending_near_fill`, `stop_threat` | `distance` in price units | `{"type":"pending_near_fill","symbol":"EURUSD","distance":0.0005}` |

Market events (`window.kind` is `minutes` or `ticks`; `window.value` is that
unit; `threshold_mode` is `ratio_to_baseline` or `zscore` unless noted):

| type | Extra required fields | Example |
|------|-----------------------|---------|
| `price_change` | `threshold_value`; `threshold_mode` may be `fixed_pct` | `{"type":"price_change","direction":"up","threshold_mode":"fixed_pct","threshold_value":0.1}` |
| `volume_spike`, `tick_count_spike`, `spread_spike`, `range_expansion` | `threshold_value` | `{"type":"volume_spike","window":{"kind":"minutes","value":5},"threshold_value":2}` |
| `tick_count_drought` | `threshold_value` (default 0.5) | `{"type":"tick_count_drought","threshold_value":0.5}` |
| `price_touch_level` | `level` in price units | `{"type":"price_touch_level","symbol":"EURUSD","level":1.0850,"tolerance":0.0002}` |
| `price_break_level` | `level`; optional `confirm_ticks` | `{"type":"price_break_level","symbol":"EURUSD","level":1.0850,"direction":"up","confirm_ticks":2}` |
| `price_enter_zone` | `lower` and `upper` in price units | `{"type":"price_enter_zone","symbol":"EURUSD","lower":1.0800,"upper":1.0850}` |

Boundary:

```powershell
mtdata-cli wait_event EURUSD --timeframe H1 --end-on '[{"type":"candle_close","timeframe":"H1"}]' --json
```

`price_source` on price watchers is `auto`, `bid`, `ask`, `mid`, or `last`.
`direction` is `up`, `down`, or `either`.

---

## Deeper detail

- Basket: pass `--symbols` (up to 12) *or* one `--symbol`, not both. The wait
  returns on the first match.
- `accept_preexisting=true` returns immediately if a state-style watcher is
  already true at startup. The default waits for a *new* transition.
- `position_opened` is a position that was not there when the wait began and is
  still open.
- `position_closed` means that nothing of the position is left. When only a part
  is closed, `position_reduced` says how much (`closed_volume`) and what is still
  open (`remaining_volume`).
- For positions, `side` is the side of the position: `sl_hit` with `side=buy`
  waits for the stop of a buy position, although a sale closes it. The answer
  calls it `position_side`.
- `reason` says what closed a position: `stop_loss`, `take_profit`, `stop_out`,
  `client` (by hand), `expert` (a program), and so on.
- Put candle-close boundaries in `end_on`, not in `watch_for`.
- `--detail full` adds elapsed timing diagnostics and poll counts. Poll cadence
  remains internal.
- `wait_event --help` repeats this contract, including complete JSON examples.
