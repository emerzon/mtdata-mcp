# Running mtdata as a local service

**Audience:** Operator

Keep the assistant plug or the website running in the background on Windows so
you do not have to start it by hand every time. For a one-off foreground run,
use [SETUP.md](SETUP.md#running-mtdata). User tours: [MCP.md](MCP.md) · [WEBUI.md](WEBUI.md).

**Related:** [Setup (run modes)](SETUP.md#running-mtdata) · [Env vars](ENV_VARS.md#mcp-server) · [Web API](WEB_API.md) · [Trading safety](TRADING_SAFETY.md)

> **Safety:** An MCP service exposes the full CLI tool surface, including `trade_*` on the MT5 account that is logged in. The Web API’s dedicated chart routes stay research-oriented, but `POST /api/v1/tools/{name}/invoke` can run the same catalog, including `trade_place`, `trade_modify`, and `trade_close`. Calls of these tools need the token as a Bearer header and are previews. A real order also needs `dry_run=false` and `confirm=true`. Bind either service to loopback, require an auth token, prefer a demo account, and read [TRADING_SAFETY.md](TRADING_SAFETY.md). See [Security hardening](#security-hardening).

---

## The MT5 desktop-session caveat (read first)

The `MetaTrader5` Python package attaches to a **running MT5 terminal**, and the terminal is a desktop GUI application. This shapes how you can host mtdata:

- The mtdata service must run **in the same interactive Windows session and user account** as the MT5 terminal it talks to.
- A classic Windows service running in **Session 0** (the isolated service session) generally **cannot see** an MT5 terminal on the user's desktop. Auto-restart is great, but Session 0 isolation breaks the MT5 connection.
- **Recommended:** run mtdata with **Task Scheduler triggered "At log on"** for the account that runs MT5 (shares the desktop session). Use [NSSM](#option-b-nssm-true-windows-service) only when MT5 runs under an always-logged-on/auto-login account and you have verified the connection works from that context.

Keep MT5 set to start on logon and log in automatically (or store credentials via `MT5_LOGIN`/`MT5_PASSWORD`/`MT5_SERVER`) so both come up together.

---

## Choose what to run

| Run this | Transport / interface | Use when |
|----------|----------------------|----------|
| `mtdata-streamable-http` | MCP over streamable HTTP | MCP clients connect by address, here `http://127.0.0.1:8000/mcp` |
| `mtdata-sse` | MCP over SSE (HTTP) | The same for older clients that only know SSE, at `http://127.0.0.1:8000/sse` |
| `mtdata-stdio` | MCP over stdio | An IDE/desktop client **spawns** the process itself (Claude Desktop, VS Code). **Not** a network service — do not daemonize it; see [SETUP.md](SETUP.md#mcp-server) |
| `mtdata-webapi` | FastAPI REST + optional built Web UI | Apps, scripts, or the React UI call REST endpoints |

`mtdata-stdio` is launched on demand by its client, so the rest of this guide targets the long-lived network services: **`mtdata-streamable-http`**, **`mtdata-sse`**, and **`mtdata-webapi`**. The examples use the first one.

---

## Step 1 — Configure the environment

Put configuration in the project `.env` (loaded on startup) or set real environment variables. [Where the settings come from](ENV_VARS.md#where-the-settings-come-from) says which file counts. Minimum for an unattended host:

```ini
# MT5 auto-login so the terminal + service can start together
MT5_LOGIN=12345678
MT5_PASSWORD=your_password
MT5_SERVER=YourBroker-Demo
MT5_SERVER_TZ=America/New_York+7   # clock of the broker's server; fits most forex brokers

# MCP server
FASTMCP_PORT=8000
MCP_AUTH_TOKEN=replace-with-a-long-random-secret

# Web API (only if you run mtdata-webapi)
WEBAPI_PORT=8001                   # use a different port if MCP already uses 8000
WEBAPI_AUTH_TOKEN=replace-with-another-long-random-secret
```

This command prints a token. Make one for each server:

```powershell
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

See [ENV_VARS.md](ENV_VARS.md#mcp-server) for every variable and its default. If you run the MCP server **and** the Web API at the same time, give them **different ports** (both default to `8000`).

---

## Step 2 — Smoke-test in the foreground

Confirm it works interactively before turning it into a service:

```powershell
# In your activated environment, with MT5 running and logged in:
mtdata-streamable-http     # or: mtdata-sse / mtdata-webapi
```

The log names the settings file, the address for clients, and the host names under which they may ask.

Then, from another terminal:

```powershell
# The Web API runs (returns {"service":"mtdata-webui","status":"ok"})
curl http://127.0.0.1:8001/health

# The Web API reaches MetaTrader (HTTP 200, or 503 if not)
curl http://127.0.0.1:8001/ready

# The MCP server runs, and it reaches MetaTrader
curl http://127.0.0.1:8000/live
curl http://127.0.0.1:8000/ready

# It asks for the token (HTTP 401)
curl -i http://127.0.0.1:8000/mcp
```

Then enter the address in your client, with the header
`Authorization: Bearer <token>` or `X-API-Key: <token>`. Stop the server with
`Ctrl+C`.

---

## Step 3 — Run it persistently

### Locate your entry-point path

Task Scheduler and NSSM need an absolute command. If you installed into a conda env, the console scripts live in that env's `Scripts` directory:

```powershell
# Resolve the absolute path to the entry point in the active environment
(Get-Command mtdata-streamable-http).Source
# e.g. C:\Users\you\miniconda3\envs\mtdata\Scripts\mtdata-streamable-http.exe
```

You can also invoke through conda without activating first:

```powershell
conda run -n mtdata mtdata-streamable-http
```

### Option A: Task Scheduler (recommended)

Task Scheduler can start mtdata **at logon in your desktop session**, which satisfies the [MT5 desktop-session caveat](#the-mt5-desktop-session-caveat-read-first). Create the task from an elevated PowerShell prompt:

```powershell
$exe = (Get-Command mtdata-streamable-http).Source
$action  = New-ScheduledTaskAction -Execute $exe -WorkingDirectory 'C:\Users\you\Documents\Code\mtdata'
$trigger = New-ScheduledTaskTrigger -AtLogOn
# Restart if it exits, and keep it running:
$settings = New-ScheduledTaskSettingsSet -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1) `
    -ExecutionTimeLimit ([TimeSpan]::Zero) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
Register-ScheduledTask -TaskName 'mtdata-mcp' -Action $action -Trigger $trigger -Settings $settings `
    -RunLevel Limited -Description 'mtdata MCP server'
```

Notes:
- Use **"Run only when user is logged on"** (the default for an interactive trigger) so the task shares the desktop session with MT5.
- A source checkout finds its `.env` from any working directory. For an installed package, name the file in `MTDATA_ENV_FILE`, for example as a variable of your Windows user. Without that, the server finds the `.env` of its `WorkingDirectory`, but takes only the account, the clock, the limits for orders, and hosts, ports and tokens from it. All other settings, such as `MTDATA_MCP_TOOLS`, `CORS_ORIGINS`, `WEBUI_DIST_DIR`, `MTDATA_MODEL_STORE`, `MTDATA_TRADE_IDEMPOTENCY_DB`, `MTDATA_OPTIONS_API_KEY` or `HF_TOKEN`, [need `MTDATA_ENV_FILE`](ENV_VARS.md#where-the-settings-come-from). The server logs which file it read, and which lines of it do not count.
- To start it immediately without logging off: `Start-ScheduledTask -TaskName 'mtdata-mcp'`.
- Repeat with `mtdata-webapi` (and a different port) if you also need the REST API.

### Option B: NSSM (true Windows service)

[NSSM](https://nssm.cc/) wraps the process as a real service with automatic restart. Only use this when MT5 runs under an **always-logged-on / auto-login** account — configure the service to run **as that user**, not `LocalSystem`, or it will not see the MT5 terminal.

```powershell
# Install (adjust the path to the resolved entry point)
nssm install mtdata-mcp "C:\Users\you\miniconda3\envs\mtdata\Scripts\mtdata-streamable-http.exe"
nssm set mtdata-mcp AppDirectory "C:\Users\you\Documents\Code\mtdata"

# CRITICAL: run as the interactive user that owns the MT5 terminal (not LocalSystem)
nssm set mtdata-mcp ObjectName ".\your-windows-user" "your-windows-password"

# Log stdout/stderr to files
nssm set mtdata-mcp AppStdout "C:\Users\you\Documents\Code\mtdata\logs\mtdata-mcp.out.log"
nssm set mtdata-mcp AppStderr "C:\Users\you\Documents\Code\mtdata\logs\mtdata-mcp.err.log"

nssm start mtdata-mcp
```

Remove later with `nssm stop mtdata-mcp` then `nssm remove mtdata-mcp confirm`.

---

## Health checks

| Service | Check | Healthy response |
|---------|-------|------------------|
| `mtdata-webapi` | `GET http://<host>:<port>/health` | `{"service":"mtdata-webui","status":"ok"}` |
| `mtdata-webapi` | `GET http://<host>:<port>/ready` | `200` when the terminal runs and is connected to the broker; `503` otherwise |
| MCP server | `GET http://<host>:<port>/live` | `200` while the MCP process can serve HTTP requests |
| MCP server | `GET http://<host>:<port>/ready` | `200` when the terminal runs and is connected to the broker; `503` otherwise |

The Web API's `/health` and `/ready` routes are also served under `/api` and
`/api/v1`. Use `/ready` when a probe should fail because the MT5 terminal is
down (`mt5_connection_error`) or has lost its broker
(`mt5_broker_connection_error`); use `/health` (Web API) or `/live` (MCP HTTP transports) for process liveness.
MCP probes remain at the server root when `FASTMCP_MOUNT_PATH` moves the MCP
protocol endpoint.

**Give a monitor a limit of several minutes.** While MetaTrader is busy, for example with a
download of old history that some program has asked for, the whole server stands still: no
check gets an answer, no progress message goes out, and `Ctrl+C` has to wait. That mostly takes
seconds, and at times minutes. A monitor that restarts the server after a few missed checks would
end its waits and trainings for nothing, so let it act after five minutes without an answer.

**Probes never start MetaTrader, and tools do.** While the terminal is closed, `/ready` answers
`503` and leaves it closed. A tool call starts it, because an unattended computer needs that after a
crash or an update. So if you close MetaTrader while an assistant works or waits, or while the web
page is open, it opens again, with the robots on its charts. To keep it closed, stop the servers
first.

---

## Clients on other computers

The servers speak plain HTTP, so the token and your orders would cross the
network in clear text. Leave them on `127.0.0.1` and use one of these ways:

- **SSH tunnel**, for yourself. Run this on the other computer, and enter
  `http://127.0.0.1:8000/mcp` there. No setting of mtdata changes.

  ```bash
  ssh -N -L 8000:127.0.0.1:8000 you@mt5-computer
  ```

- **A proxy with TLS** on the MetaTrader computer, such as Caddy. Set
  [`MCP_AUTH_TOKEN`](#step-1--configure-the-environment) first: without it, everybody who
  finds the address could trade on your account. Then set
  `MCP_ALLOWED_HOSTS=mt5.example.com:*`, so that the server accepts the name. It does not
  start with such a name unless the token has at least 24 characters. Clients enter
  `https://mt5.example.com/mcp`.

  ```text
  mt5.example.com {
      reverse_proxy 127.0.0.1:8000
  }
  ```

  For the Web API, set `WEBAPI_AUTH_TOKEN` in the same way before you put a proxy in front of
  it. Both servers refuse a request that says that it came through a proxy, unless the token is
  hard to guess. Caddy says so by itself. nginx does not: without further settings, it makes
  everybody look like a program on this computer, and only the token keeps strangers out.
  Add these lines to its `location`:

  ```text
  proxy_set_header Host $host;
  proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
  ```

In a network that you trust, the server can also listen itself. It then needs
`FASTMCP_HOST=0.0.0.0`, `FASTMCP_ALLOW_REMOTE=1`, `MCP_ALLOWED_HOSTS` with the
name or IP address of this computer (`192.168.1.10:*`), and a token of at least
24 characters. Update Python to 3.14.11 or later first: with an older one, everybody in
the network can end the server with many open connections, also without the token. The log
says so at the start.

---

## Security hardening

- **Stay on loopback** (`127.0.0.1`) unless you truly need remote access. Non-loopback binds require `FASTMCP_ALLOW_REMOTE=1` / `WEBAPI_ALLOW_REMOTE=1` **and** an auth token.
- **Know who gets in** — without `MCP_AUTH_TOKEN`, every program on the computer can send real orders over MCP. [This table](MCP.md#which-entry-point) compares the ways in.
- **Always set a token** — `MCP_AUTH_TOKEN` (SSE/streamable-HTTP) and `WEBAPI_AUTH_TOKEN` (Web API). Clients then send `Authorization: Bearer <token>` or `X-API-Key: <token>`. Web API calls that can change something, such as orders and trainings, accept the Bearer form only. A few addresses stay [open without a token](WEB_API.md#open-without-a-token).
- For the bundled Web UI, enter `WEBAPI_AUTH_TOKEN` through the toolbar's **Auth** control. The value remains in memory for that tab only and is not persisted.
- **Pin CORS** — set `CORS_ORIGINS` to explicit origins. A wildcard `*` is rejected when credentials are enabled.
- **Firewall** — if you expose a non-loopback port, restrict it to trusted source IPs.
- **Demo first** — the service can execute live trades. Validate on a demo account before pointing it at anything real.

---

## Logging

- The servers log to stdout/stderr; capture it via the scheduler action, NSSM (`AppStdout`/`AppStderr`), or a redirect wrapper (`mtdata-streamable-http *> logs\mtdata-mcp.log`).
- Control how much the MCP server logs with `FASTMCP_LOG_LEVEL` (`DEBUG`, `INFO`, `WARNING`, `ERROR` or `CRITICAL`).
- Stored forecast models and the list of trainings are under `~/.mtdata/` (see [ENV_VARS.md](ENV_VARS.md#async-training--model-store)) and survive a restart. A training that is still running ends with its server, so start it again afterwards.

---

## Updating and restarting

1. Stop the task/service (`Stop-ScheduledTask` or `nssm stop`).
2. Pull changes and reinstall if dependencies changed (`pip install -e .` or `pip install -r requirements.txt`).
3. Start it again. mtdata loads tools and settings fresh on each start.

Is your version from 15 December 2026 or older? Then read [Move from an older version](UPGRADING.md)
first: some settings, parameters, and fields of answers are different now.

---

## Common pitfalls

- **Port already in use** — the MCP server and Web API both default to `8000`. Give each its own port.
- **Service can't reach MT5** — almost always Session 0 isolation (Option B run as `LocalSystem`) or MT5 not logged in. Prefer [Option A](#option-a-task-scheduler-recommended), or run NSSM as the interactive user.
- **Entry point not found** — the scheduler/service runs without your shell's `PATH`; use the absolute `Scripts\*.exe` path or `conda run -n <env> ...`.
- **`.env` ignored, or some of its lines** — look for "Settings file" and "these lines do not count" at the start of the log. Name the file in `MTDATA_ENV_FILE`, or use real environment variables in the task/service definition.

---

## See Also

- [SETUP.md](SETUP.md#running-mtdata) — Interactive/foreground runs and MCP client (stdio) config
- [ENV_VARS.md](ENV_VARS.md) — Full environment-variable reference
- [WEB_API.md](WEB_API.md) — REST endpoints, authentication, and response style
- [TROUBLESHOOTING.md](TROUBLESHOOTING.md) — Connection and startup issues
