# Troubleshooting

**Audience:** User

Something broken? Start with a **small read-only snapshot** — it usually tells you whether the problem is install, MetaTrader 5 connection, symbol visibility, or history. Then jump to the matching section below.

**Related:** [Setup](SETUP.md) · [Web UI](WEBUI.md) · [CLI](CLI.md) · [Limitations](LIMITATIONS.md) · [Timestamps](TIMESTAMPS.md) (Operator)

---

## Start here: diagnostic snapshot

```bash
python --version
mtdata-cli --help
mtdata-cli symbols_list --limit 10
mtdata-cli symbols_describe EURUSD --json
mtdata-cli data_fetch_candles EURUSD --timeframe H1 --limit 5 --json
```

If the Web API is involved, also check:

```bash
mtdata-webapi
curl http://127.0.0.1:8000/api/v1/health
curl http://127.0.0.1:8000/api/v1/ready
```

`/health` confirms that the Web API process responds; `/ready` also checks the
terminal and its connection to the broker. For `mtdata-sse` or `mtdata-streamable-http`, use `/live` for
process liveness and `/ready` for MT5 readiness.

Keep the first troubleshooting pass read-only. Do not use `trade_place`, `trade_modify`, or `trade_close` while diagnosing setup issues unless you are intentionally testing on a demo account.

---

## Web UI

User tour: [WEBUI.md](WEBUI.md).

| What you see | What to try |
|--------------|-------------|
| Enablement page / “build the UI” instead of a chart | In `webui/`: `npm ci && npm run build`, then restart `mtdata-webapi`. |
| “This page and the server come from different versions” | One of them was updated without the other. In `webui/`: `npm ci && npm run build`, restart `mtdata-webapi`, and reload the page. |
| The page does not load any more, although the server still runs | Restart the server. If you start it with the `uvicorn` command, add `--loop asyncio:SelectorEventLoop` or use `mtdata-webapi`: see [Running the server](WEB_API.md#running-the-server). |
| Chart opens but stays empty | Pick a symbol that exists in MetaTrader 5 Market Watch, then reload. |
| Connection chip is not ready | MetaTrader 5 must be running, logged in and connected to the broker (its status bar shows that). Check `http://127.0.0.1:8000/api/v1/ready`. |
| Nothing answers for a while, not even `/health` | MetaTrader is busy, for example with a download of old history, and the whole server [waits for it](DEPLOYMENT.md#health-checks). It goes on by itself. |
| Overlay or forecast banner error | The rest of the chart can still work. Retry after `/ready` is healthy. |
| Auth control / 401 | Enter the same token as `WEBAPI_AUTH_TOKEN`. It lives only in this tab. |
| 403 with `web_api_foreign_site` | Without a token, the API answers only this computer. Open the page as `http://127.0.0.1:8000/app/`, or [set a token](WEB_API.md#authentication) to use another name. |
| Tools invoke of `wait_event` is refused | That tool is omitted from the Web runner. Use the [CLI wait guide](WAIT_EVENT.md) instead. |
| Tools confirm box for `trade_place` | That can send a **real** order if dry-run is off. Demo account; see [TRADING_SAFETY.md](TRADING_SAFETY.md). |

---

## Connection Issues

### The MCP server refuses clients over HTTP

| Answer | What to do |
|--------|------------|
| 401 | Send the token of `MCP_AUTH_TOKEN` as `Authorization: Bearer <token>`. |
| 404 | The address ends in `/mcp` for `mtdata-streamable-http` and in `/sse` for `mtdata-sse`. If it worked before, the session has ended, for example because the server was restarted: connect again. |
| 421 `Invalid Host header` | Add the name that the client uses to [`MCP_ALLOWED_HOSTS`](ENV_VARS.md#mcp-server). |
| 403 `Invalid Origin header` | Add the address of the web page to `MCP_ALLOWED_ORIGINS`. |

### "Could not connect to MT5" or Empty Data

**Checklist:**
1. MetaTrader 5 terminal is installed and running
2. Terminal is logged in to a broker account
3. Symbol is visible in Market Watch

**Test connection:**
```bash
mtdata-cli symbols_list --limit 10
```

If this works but candles fail:
- Check symbol spelling (case-sensitive for some brokers)
- Ensure symbol is added to Market Watch in MT5

### "The MT5 terminal has no connection to the broker"

The terminal runs, but it has lost its broker: the internet connection is
down, the login failed, or the broker is in maintenance. mtdata goes on to
answer with what the terminal has stored, and adds this warning to every
answer. Quotes then count as unusable (`freshness_reason:
no_broker_connection`), orders are refused before they are sent, and `/ready`
returns `503`.

The terminal reconnects by itself. If it does not, look at its status bar and
log in again (**File > Login to Trade Account**).

---

## Parameter Errors

### "validation error ... Field required"

**Example:**
```
1 validation error for InputSchema
symbol
  Field required [type=missing, input_value={}, input_type=dict]
```

**Cause:** A required parameter is missing.

**Solution:** Check command help and provide required arguments:
```bash
mtdata-cli forecast_generate --help
mtdata-cli forecast_generate EURUSD --horizon 12  # symbol is positional
```

### "Invalid choice" for Timeframe/Method/Mode

**Cause:** Invalid value for a constrained parameter.

**Solution:** Use `--help` to see allowed values:
```bash
mtdata-cli forecast_volatility_estimate --help
mtdata-cli patterns_detect --help
```

**Supported timeframes:** `M1`, `M2`, `M3`, `M4`, `M5`, `M6`, `M10`, `M12`, `M15`, `M20`, `M30`, `H1`, `H2`, `H3`, `H4`, `H6`, `H8`, `H12`, `D1`, `W1`, `MN1`. Broker history availability may vary.

### "Unknown parameter" in --params

**Example:**
```bash
--params "invalid_param=5"
```

**Solution:** The error names the settings that exist. This explains them:
```bash
mtdata-cli forecast_list_methods --search holt --detail full
mtdata-cli indicators_describe rsi
```

---

## Model/Library Issues

### "Method X not available"

**Cause:** Required optional dependency not installed.

**Solution:** Check availability:
```bash
mtdata-cli forecast_list_methods --limit 100
```

The table `unavailable` says why a method does not work here. If packages are installed but do not fit
together, it names the command that repairs them. Otherwise, install what is missing:

If you're installing mtdata extras, run the extra commands below from the repository root.

```bash
pip install -e ".[forecast-foundation]"  # For Chronos
pip install statsforecast              # For StatsForecast models
pip install arch                       # For GARCH
pip install statsmodels                # For ARIMA/ETS + causal_discover_signals
pip install QuantLib                   # For barrier option pricing & Heston calibration
pip install -e ".[forecast-timesfm]"   # For TimesFM 2.5 and 3
```

`timestral` is not on PyPI: [install it from its repository](SETUP.md#timestral).

### "torchvision was built for torch 2.11.0, but torch 2.13.0 is installed"

**Cause:** Chronos and the [news embeddings](ENV_VARS.md#news-embeddings) load `torchvision` if it is
there, although they do not need it. A `torchvision` that was built for another version of `torch` keeps
all of their models from loading.

**Solution:** Run the command from the message. It installs the `torchvision` that fits your `torch`:
```bash
python -m pip install --upgrade torchvision "torch==2.13.0"
```

`timesfm` and `timestral` do not load `torchvision` and work in the meantime.

### "torchvision 0.29.2+cu132 needs a torch with CUDA, but torch 2.16.0 is installed for the CPU only"

**Cause:** `pip` has updated `torch` from PyPI, which on Windows only offers builds for the processor
(CPU). The build that used your graphics card is gone, and `torchvision` no longer fits.
`python -m pip check` does not notice this.

**Solution:** To use the graphics card again, install both from PyTorch's own address. Here, `cu132`
stands for CUDA 13.2; [PyTorch's page](https://pytorch.org/get-started/locally/) names the others:
```bash
python -m pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu132
```

If you do not need the graphics card, run the command from the message instead. Without one, a
forecast takes a few seconds.

### "Import error" or "Module not found"

**Solution:** Install the package or use a different method:
```bash
pip install <missing_package>
```

Or check if a similar method is available without extra dependencies:
```bash
mtdata-cli forecast_list_library_models native  # Native methods have minimal deps
```

---

## Output Issues

### Output is Hard to Parse

**Solution:** Use JSON format:
```bash
mtdata-cli symbols_describe EURUSD --json
mtdata-cli forecast_generate EURUSD --horizon 12 --json
```

**Operator:** pipe to `jq` if you already use it:

```bash
mtdata-cli forecast_generate EURUSD --json | jq '.forecast'
```

### Output is Too Verbose

**Solution:** Keep the default compact detail level, or set `--detail compact` explicitly.

### Indicator Values Are Missing

**Cause:** Some values cannot be calculated. They are `null`, and the warning
`indicator_values_missing` names the indicator. Usually your broker's history
begins shortly before these candles, or the bars do not move at all.

**Solution:** Choose a later start or a shorter period of the indicator. A larger
`--limit` does not help: mtdata loads the bars that an indicator needs before the
first candle by itself.

```bash
# See what the parameters mean
mtdata-cli indicators_describe rsi

# Try a shorter period
mtdata-cli data_fetch_candles EURUSD --indicators "rsi(7)"
```

---

## Data Issues

### No Data Returned

**Possible causes:**
- Symbol not in Market Watch
- Time range has no data: a weekend, a holiday, or the daily pause of index CFDs
  from 17:00 to 18:00 in New York. [MARKET.md](MARKET.md) lists the trading hours
- Broker doesn't provide history for this symbol
- MT5 answers with an error (`data_fetch_candles_provider_failure`): it has no
  connection, or its history begins after the period that you asked for

**Solution:**
```bash
# Check if symbol exists
mtdata-cli symbols_list --limit 100

# Try without date filters
mtdata-cli data_fetch_candles EURUSD --limit 100
```

### Timestamps Look Wrong

**Cause:** Times that are 2 or 3 hours off mean that mtdata does not know the
clock of your broker's server. Any other shift usually comes from your local
timezone.

**Solution:** Set both in `.env`, then restart the CLI, MCP server, or Web API:
```ini
CLIENT_TZ=UTC
MT5_SERVER_TZ=America/New_York+7
```

This clock fits most forex brokers. If yours is another one, an error or a
warning says so and names the clock that fits the stored bars. For details run
the same request with `--detail full` and look at `clock_basis` and
`timezone_note`. Never shift the times yourself. More:
[TIMESTAMPS.md](TIMESTAMPS.md).

### "The newest MT5 quote is ... minutes ahead of the PC clock"

**Cause:** No quote comes from the future, so one of two clocks is wrong: the
broker's clock in `.env`, or the clock of your PC. All tools that need bars, ticks,
or deals fail with `mt5_clock_error` until it is right.

**Solution:** If the message names a value for `MT5_SERVER_TZ`, set it and restart
mtdata. If it says that the PC clock is wrong, correct that as described below.
Some brokers change their clock a few minutes after New York. If you see the
message on such a Sunday morning, just wait.

### All Quotes Look Old or Come From the Future

**Cause:** The clock of your PC is wrong. mtdata notices this as soon as a new
quote arrives, corrects the ages and says so, for example "The PC clock is 45 s
slow". Without a new quote it cannot tell a wrong clock from a dead connection.

**Solution:** Open Windows **Settings → Time & language → Date & time**, turn on
**Set time automatically** and press **Sync now**. Details:
[If the PC clock is wrong](TIMESTAMPS.md#if-the-pc-clock-is-wrong).

### Volume is Always Zero

**Cause:** Forex spot typically has indicative volume (tick count, not real volume).

**Note:** This is expected for most forex pairs. Use volume-based indicators cautiously.

### Time Range Looks Valid but Still Returns No Rows

**Possible causes:**
- The market was closed for the requested interval.
- Your broker has limited historical depth for that symbol/timeframe.
- The symbol name differs by broker suffix, for example `EURUSD.r` or `EURUSDm`.

**Solution:**
```bash
mtdata-cli symbols_list --search-term EURUSD --limit 20
mtdata-cli data_fetch_candles EURUSD --timeframe H1 --limit 100 --json
```

If the broker uses a suffix, rerun the command with the exact symbol shown by `symbols_list`.

---

## Performance Issues

### Command is Slow

**Possible causes:**
- Large `--lookback` or `--limit`
- Complex model (Chronos, GARCH)
- First run of pre-trained model (downloading weights)

**Solutions:**
1. Reduce data size: `--limit 500` instead of `--limit 5000`
2. Use faster methods: `theta` instead of `chronos3`
3. Keep the default method of the barrier tools, which needs no simulation. For the others, reduce the paths: `--params "n_sims=2000"`

### MetaTrader Stops Answering After a Request for Old Bars

**Cause:** The terminal keeps only the bars that somebody asked for before. For older ones it
first downloads the missing years from the broker, for every program that uses the terminal.
That can take several minutes, and new connections wait or fail in the meantime.

**Solution:**
- Wait until the download is complete. The next request for the same bars is fast.
- Ask for a shorter period, or for larger bars such as `H1` instead of `M1`.
- Load long histories while no trading program depends on the same terminal.

### Memory Error

**Cause:** Large data or too many simulations.

**Solution:**
- Reduce `--limit`
- Reduce `n_sims` for barrier methods that simulate paths
- Use streaming instead of batch when possible

---

## Trading Safety Issues

### A Trading Command Might Execute Live

**Cause:** `trade_*` commands operate on the MT5 account currently logged into the terminal. `trade_place`, `trade_modify`, and `trade_close` default to preview mode, but live execution is possible when you set `--dry-run false`.

**Immediate checks:**
```bash
mtdata-cli trade_account_info --json
mtdata-cli trade_get_open --json
mtdata-cli trade_get_pending --json
```

**Safer next steps:**
1. Confirm whether the MT5 terminal is logged into demo or live. Every preview says so in `account`.
2. Use exact tickets for `trade_close` and `trade_modify`.
3. Preview supported actions with `--dry-run true`.
4. Configure guardrails such as `MTDATA_TRADING_ENABLED=0`, `MTDATA_TRADE_ALLOWED_SYMBOLS`, and `MTDATA_TRADE_MAX_RISK_PCT_OF_EQUITY` in [ENV_VARS.md](ENV_VARS.md#trade-guardrails).

---

## Getting Help

### Search Commands by Topic
```bash
mtdata-cli --help forecast
mtdata-cli --help barrier
mtdata-cli --help indicators
```

### Get Command-Specific Help
```bash
mtdata-cli forecast_generate --help
mtdata-cli regime_detect --help
```

### Enable Debug Mode
It writes the log and the place in the code where an error came from to stderr.

PowerShell:
```powershell
$env:MTDATA_CLI_DEBUG = "1"
mtdata-cli forecast_generate EURUSD --horizon 12
$env:MTDATA_CLI_DEBUG = $null
```

Bash:
```bash
MTDATA_CLI_DEBUG=1 mtdata-cli forecast_generate EURUSD --horizon 12
```

---

## Optional Dependency Issues

### Manual stock-pattern Extra Fails to Install

**Symptom:** `stock-pattern` cannot be installed via pip because that repository has no packaging metadata.

**Solution:**
1. Make sure Git is installed and available on `PATH`.
2. Install the stable base stack first:
   ```bash
   pip install -r requirements.txt
   ```
3. Follow the manual copy steps in [SETUP.md](SETUP.md#5-manual-stock-pattern-installation).

If that still fails, leave it out and use the rest of mtdata without that integration. CNBC news (`ycnbc`), TimesFM and Chronos are available from package-index extras.

### QuantLib Import Error

**Symptom:** `options_barrier_price` or `options_heston_calibrate` says that it needs QuantLib, or `options_chain` shows no Greeks for data from Yahoo.

**Solution:**
```bash
pip install QuantLib
```
On Windows, a pre-built wheel is available. On Linux, you may need build tools (`cmake`, `swig`).

### Finviz Errors

**Symptom:** `calendar`, `equity_profile`, `screener`, `asset_performance`, or a provider page of `news` answers with an error.

An answer without rows is not a fault: Finviz really lists nothing for your
question. If a page does not come or cannot be read, you get an error instead,
and its `error_code` tells you why:

| `error_code` | What happened | What to do |
|--------------|---------------|------------|
| `finviz_parse_error`, `finviz_endpoint_moved`, `dependency_missing` | Finviz changes its pages now and then, and the installed packages do not know the new ones. | Compare the version in `pip show finvizfinance` with the one in `pyproject.toml`. Then update from the repository root: `git pull`, `pip install -e .` |
| `finviz_provider_blocked` | Finviz takes your requests for those of a robot. | Wait a few minutes. A VPN or proxy makes this more likely. |
| `finviz_rate_limited` | Too many requests in a short time. | Wait for `retry_after_seconds`. |
| `finviz_connection_error`, `finviz_timeout` | finviz.com cannot be reached. | Check the internet connection and the firewall. |
| `finviz_symbol_not_found`, `finviz_unsupported_symbol` | The symbol is not a share listed in the US. | Pass the US ticker, such as `AAPL`. |
| `finviz_no_data` | The page was read, but Finviz lists nothing of this kind, for example no insider trades. | Nothing is wrong. |

Right after Finviz has changed its pages, there may be no update yet. The data
from your broker do not depend on Finviz, so all other tools keep working.

### Optuna or cmaes Not Available

**Symptom:** `forecast_tune_optuna` fails because `optuna` is missing, or
`forecast_barrier_optimize` with `sampler=cmaes` asks for `cmaes`.

**Solution:** `optuna` is installed with mtdata. If it is missing, your installation is
older than that change. Update it from the repository root:
```bash
pip install -e .
pip install cmaes  # only for sampler=cmaes
```

### Neural Forecast Models Unavailable

**Symptom:** `forecast_list_methods --search nhits` lists the method under `unavailable`. The same goes for `tft`,
`patchtst` and `nbeatsx`.

**Cause:** They do not work with current versions of NeuralForecast, which refuses the way in which
mtdata numbers the bars. Installing the package does not help.

**Instead:** For volume and the size of bars, use a [foundation model](forecast/METHODS.md#foundation-models-pretrained)
such as `chronos3`. For prices, you miss little: no method was reliably better than repeating the last price.

---

## Quick Fixes

| Issue | Quick Fix |
|-------|-----------|
| MT5 not connecting | Restart MT5 terminal, ensure login |
| Missing parameter | Check `--help` for required arguments |
| Invalid timeframe | Use a supported MT5 interval listed in the Timeframe section above |
| Method not available | Check `forecast_list_methods` and install deps |
| Output hard to read | Add `--json` |
| Wrong timestamps | Set `CLIENT_TZ=UTC` and `MT5_SERVER_TZ=America/New_York+7` in `.env`, restart, and read the `warnings` |
| Command slow | Reduce `--limit`, use faster method |
| QuantLib import error | `pip install QuantLib` |
| Finviz error | Look at `error_code`: [Finviz Errors](#finviz-errors) |
| Optuna not found | `pip install -e .` from the repository root |
| Neural models unavailable | They do not work at the moment; for volume, use `chronos3` |

---

## See also

- [SETUP.md](SETUP.md) — Install and first connection
- [CLI.md](CLI.md) — Commands and output
- [LIMITATIONS.md](LIMITATIONS.md) — Known caveats
- [TIMESTAMPS.md](TIMESTAMPS.md) — Shifted candle times
- [TRADING_SAFETY.md](TRADING_SAFETY.md) — Live order concerns
