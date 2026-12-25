# Known limitations

**Audience:** User / Operator

Practical caveats that are easy to miss when you are new. Read this before deep integrations so you pick the right path and avoid surprises.

**Related:** [Setup](SETUP.md) · [Web UI](WEBUI.md) · [Forecast methods](forecast/METHODS.md) · [Timestamps](TIMESTAMPS.md) · [Trading safety](TRADING_SAFETY.md)

## Operational limits

| Area | What to Know | Recommended Practice |
|------|--------------|----------------------|
| MT5 platform | The MetaTrader 5 Python package is Windows-only. | Run mtdata on Windows, or connect to a Windows host from another machine. |
| Live trading | `trade_*` commands operate on the MT5 account currently logged into the terminal. | Use a demo account first and preview supported actions with `--dry-run true`. |
| Web API coverage | Dedicated chart routes (`/history`, `/forecast/price`, …) are a focused research subset. The Tools invoke path (`POST /api/v1/tools/{name}/invoke`) can run almost the full CLI/[MCP](GLOSSARY.md#mcp-model-context-protocol) catalog, including `trade_*`. These need the token and stay previews without `dry_run=false` and `confirm=true`. Long-running tune tools and `wait_event` stay omitted. | Use the [Web UI guide](WEBUI.md) for the chart; [WEB_API.md](WEB_API.md) for routes; CLI or MCP for `wait_event` and Optuna/genetic tuning, or `forecast_optimize_hints` with one timeframe, which runs the same search over HTTP. |
| Market depth | `market_depth_fetch` is disabled unless explicitly enabled and requires broker DOM data. | Set `MTDATA_ENABLE_MARKET_DEPTH_FETCH=1` only when your broker supports it. |
| Options chains | Without a key they come from Yahoo, which refuses some requests, sends quotes about 15 minutes late and does not say how old they are. | Set `MTDATA_OPTIONS_API_KEY` for chains from Tradier. `option_chain_quality` tells how far you can trust the quotes. `options_barrier_price` needs no provider. See [OPTIONS_QUANTLIB.md](OPTIONS_QUANTLIB.md). |
| Forecast methods | Method availability depends on installed optional dependencies. Defaults can differ by method. | Check `forecast_list_methods --json`; unavailable methods remain visible with their missing requirements. See [forecast/METHODS.md](forecast/METHODS.md), and set important `--params` explicitly. |
| Long histories | One read covers at most 150,000 bars; for minute bars that is about 100 days. Larger requests fail with `history_request_too_large`. MetaTrader downloads old bars when somebody asks for them and answers no program meanwhile, so even a few bars from an old date can keep it busy. | Use a longer timeframe or a shorter period. Load old history when no trading program needs the terminal. |
| Stock splits | Brokers often leave the jump of a split in their prices. If a stock falls overnight to a third, a fifth or another usual part of its price, or rises in the same way, analyses put the older prices on the new level, and a warning gives the date. A smaller jump, such as to a half, can be bad news as well, so it is only named. `data_fetch_candles` shows the prices of your broker. | Look up the date that the warning names. Without a split on that day, the analysis leaves out a real crash or rise. If a smaller jump was a split, start the analysis after it. |
| Timestamps | MetaTrader stamps with the clock of the broker's server; mtdata converts to UTC. External providers have conventions of their own. | Set `MT5_SERVER_TZ` and `CLIENT_TZ=UTC`; see [TIMESTAMPS.md](TIMESTAMPS.md) and keep the `timezone` field with saved results. |

## Where the details live

| Topic | Doc |
|-------|-----|
| Response envelope, `detail` / `output_fields`, pagination | [OUTPUT.md](OUTPUT.md) |
| Forecast method defaults and dependencies | [forecast/METHODS.md](forecast/METHODS.md) |
| Timestamp policy | [TIMESTAMPS.md](TIMESTAMPS.md) |
| Trading dry-run, guardrails, broker behavior | [TRADING_SAFETY.md](TRADING_SAFETY.md) |
| Long-lived MCP / Web API service | [DEPLOYMENT.md](DEPLOYMENT.md) |

## If you are unsure

Stay on **read-only** commands until account, symbol, timezone, and risk controls are clear:

```bash
mtdata-cli symbols_list --limit 10
mtdata-cli data_fetch_candles EURUSD --timeframe H1 --limit 50 --json
mtdata-cli forecast_generate EURUSD --timeframe H1 --horizon 12 --method theta --json
```

Only then consider `trade_*` — on demo, with [TRADING_SAFETY.md](TRADING_SAFETY.md).
