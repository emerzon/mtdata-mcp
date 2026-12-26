# Use mtdata from an AI assistant

**Audience:** User

An AI assistant can call mtdata the same way you would type commands — fetch
candles, run a forecast, read news — while you stay in the chat.

**MCP** (Model Context Protocol) is just the plug that lets the assistant
discover and call those tools. You do not need to learn the protocol.

**Dense terms:** [MCP](GLOSSARY.md#mcp-model-context-protocol) · [Dry-run](GLOSSARY.md#dry-run) · [Trade guardrails](GLOSSARY.md#trade-guardrails)

**Related:** [Setup](SETUP.md) · [Trading safety](TRADING_SAFETY.md) · [CLI](CLI.md) · [Run as a service](DEPLOYMENT.md) (Operator)

---

## Safety first

The assistant sees the **full** tool list, including `trade_place`,
`trade_modify`, and `trade_close`. Those talk to the MetaTrader 5 account that
is logged in right now.

- Use a **demo** account until you trust the setup.
- Trading tools default to **preview** (dry-run). A request reaches MT5 only
  when you explicitly pass `dry_run=false`.
- Optional account caps (allowed symbols, max size, max risk %) are in
  [ENV_VARS.md](ENV_VARS.md#trade-guardrails).

A good first prompt:

> Use mtdata to fetch the last 50 H1 candles for EURUSD and a Theta forecast
> for the next 12 hours. Do not place or modify any orders.

---

## Which entry point?

| You want… | Run | Address to enter |
|-----------|-----|------------------|
| The assistant **starts** mtdata itself (Claude Desktop, Cursor, VS Code) | `mtdata-stdio` | none, only the command |
| A long-lived server the client connects to over HTTP | `mtdata-streamable-http` | `http://127.0.0.1:8000/mcp` |
| The same for older clients that only know SSE | `mtdata-sse` | `http://127.0.0.1:8000/sse` |

`mtdata-stdio` should **not** be installed as a Windows service. The client
spawns it. For a background HTTP server, see [DEPLOYMENT.md](DEPLOYMENT.md).

They differ in who can use the tools, and in what a real order needs:

| Way in | Who gets in | Previews | Real orders |
|--------|-------------|----------|-------------|
| `mtdata-stdio` | Only the program that started it | Always possible | `dry_run=false` |
| MCP over HTTP | Every program on the computer. With `MCP_AUTH_TOKEN`, only those that send the token | Always possible | `dry_run=false` |
| [Web API](WEB_API.md) | Every program on the computer, but orders and previews need `WEBAPI_AUTH_TOKEN` | Token | Token, `dry_run=false` and `confirm=true` |

---

## Claude Desktop (stdio)

After installing this repo (PyPI package **`mtdata-mcp`**, CLI **`mtdata-cli`**),
ask for the full path of the server in the terminal where you use `mtdata-cli`:

```powershell
(Get-Command mtdata-stdio).Source
```

Claude Desktop does not know your Python environment, so it needs this path. Write
it into `claude_desktop_config.json`, with two backslashes for each one:

```json
{
  "mcpServers": {
    "mtdata": {
      "command": "C:\\Users\\you\\miniconda3\\envs\\mtdata\\Scripts\\mtdata-stdio.exe",
      "env": {
        "MTDATA_ENV_FILE": "C:\\Users\\you\\mtdata\\.env"
      }
    }
  }
}
```

Restart Claude Desktop. You should see mtdata tools in the tool list. Keep
MetaTrader 5 running in the same Windows session.

The `env` block says where your `.env` file with the settings is. Without a file,
write them into the block itself, for example your broker's clock as
`"MT5_SERVER_TZ": "America/New_York+7"`, your own time zone as `CLIENT_TZ`, and
trade limits. They win over the file. See
[where the settings come from](ENV_VARS.md#where-the-settings-come-from).

---

## Other MCP clients

Point the client at `mtdata-stdio` the same way, or start
`mtdata-streamable-http` and enter its address. The server prints the address
when it starts; port and path can be changed [in the settings](ENV_VARS.md#mcp-server).
Clients on other computers need a token and
[some preparation](DEPLOYMENT.md#clients-on-other-computers).

---

## Fewer tools, more room

An assistant reads the descriptions of all tools before your first question,
about 65,000 tokens. If your model has less room, or you only need some of them,
name the categories or tools to offer:

```json
"env": { "MTDATA_MCP_TOOLS": "symbols,market,news,data_fetch_candles,forecast_generate,trade_get_open" }
```

The categories are `data`, `symbols`, `market`, `news`, `forecast`, `analysis`,
`methods`, `pattern_regime`, `research`, `report`, `options` and `trading`. The
tool `tools_list` is always there. It finds tools for a question such as "cancel
order", also those that you have left out, and says so.

This only shortens the list. To limit trading, use
[guardrails](TRADING_SAFETY.md#account-guardrails).

---

## Calls that take long

Waits, searches and trainings can take minutes, and clients stop waiting at some
point: many after 60 seconds, some later. mtdata sends a progress message every
10 seconds. A client that asks for them and counts them as a sign of life, such
as Claude Code, then waits on. While MetaTrader itself is busy, for example with a
download of old history, the server stands still and sends nothing.

If yours gives up anyway:

- **Raise its limit.** In Claude Code that is `timeout`, in milliseconds, in the
  entry of the server in `.mcp.json`.
- **Wait in short steps.** Call `wait_event` with `max_wait_seconds=50` and
  repeat it. Look at `trade_get_open` in between, because what happens between two
  waits is not reported. Only if you name an `order_ticket` or a `position_ticket`,
  the next wait says at once what has become of it. `forecast_task_wait` can be
  repeated as well.
- **Limit searches and reports.** `forecast_tune_optuna`, `forecast_tune_genetic`
  and `forecast_optimize_hints` take `max_search_time_seconds`. Set it to half of
  your client's limit or less, because the forecasts before and after the search
  come on top. `report_generate` takes `max_runtime`.
- **Train in the background.** `forecast_train` does so by itself, and
  `forecast_generate` with `async_mode=true`. Ask for the result later with
  `forecast_task_status`.

An analysis runs on to its end, even if your client has given up on it. It takes computing
time, but does not hold up orders, closes and the list of your positions, which have threads
of their own.

Up to 16 waits run at a time, and one more gets the answer `too_many_waits`. A wait
that its client has forgotten counts until it ends, at the latest eight days after the
last request of that client over streamable HTTP.
[Trading safety](TRADING_SAFETY.md#trade_place) says what becomes of an order, and of a
close of several positions, whose client has given up.

---

## What to try first (read-only)

Ask the assistant to:

1. `symbols_list` — can MetaTrader 5 see markets?
2. `data_fetch_candles` on one symbol.
3. `forecast_generate` with method `theta`.
4. `news` if you want headlines next to the chart.

Stay off `trade_*` until you have read [TRADING_SAFETY.md](TRADING_SAFETY.md).

---

## Ready-made prompts

You do not have to write the instructions for a trading assistant yourself. The folder
`prompts/` has some, and tests check every call in them.

| File | For whom |
|------|----------|
| [mtdata_tool_playbook.md](../prompts/mtdata_tool_playbook.md) | Every assistant that trades: how to read answers, how much to risk, and how to send an order once and check it. **The five below need it, too** |
| [trader.md](../prompts/trader.md) | You want one market traded, over minutes, hours or days as the market allows |
| [agent_intraday_trend.md](../prompts/agent_intraday_trend.md) | You want to follow a trend for some hours |
| [agent_liquidity_scalper.md](../prompts/agent_liquidity_scalper.md) | You want very short trades in the direction of the last moves |
| [agent_range_reversion.md](../prompts/agent_range_reversion.md) | You want trades from the edge of a range back to its middle |
| [agent_risk_supervisor.md](../prompts/agent_risk_supervisor.md) | You run several of them and want one that watches the whole account |

Give the assistant the file and the playbook, with your broker's name for the market in
place of `{{SYMBOL}}`. `trader.md` has it at its end, as `$1`, and as `$2` the most lots
that may be open.

**All five send orders without asking you.** They look at a preview first, and then
pass `dry_run=false`. `trader.md` also manages positions that you or another program
have opened in its market, and the supervisor those of the whole account. Start on a
demo account, and set [guardrails](TRADING_SAFETY.md#account-guardrails), which hold
whatever an assistant decides. The prompts limit what a trade can lose. They do not
promise that the trades earn money.

---

## Deeper detail

- Tool names and flags match the [CLI](CLI.md): `--stop-loss` there is the
  argument `stop_loss` here.
- A call with a name that the tool does not have, such as `sl`, is refused before
  anything runs. The answer says which name to use.
- Several values for one argument can be a list or a text with commas:
  `symbols=["EURUSD", "GBPUSD"]` means the same as `symbols="EURUSD,GBPUSD"`.
- Each tool says in its annotations whether it only reads (`readOnlyHint`). A
  client can use that to ask you before orders and not before quotes.
- Tools answer with the short text that the CLI prints. A client that wants
  JSON passes `json=true` in the call; the fields are the same. Failures are
  marked with `isError`, as the protocol provides.
- Compact results omit healthy telemetry and surface non-nominal conditions
  once in `warnings`. Use `detail=full` for the consolidated `meta` envelope,
  or `output_fields` for one normally-full path without restoring everything.
- Long-running training belongs in an interactive shell, MCP, or the Web API —
  not a one-shot `mtdata-cli` process. See [FORECAST.md](FORECAST.md).
- Output shape: [OUTPUT.md](OUTPUT.md).
