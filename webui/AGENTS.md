# webui/ — React Frontend

React + Vite + Tailwind single-page app for chart visualization and forecast interaction. Proxies to FastAPI backend on `:8000`. Product goal: [docs/WEBUI_GOAL.md](../docs/WEBUI_GOAL.md). REST coverage: [docs/WEBUI_API_COVERAGE.md](../docs/WEBUI_API_COVERAGE.md). Full MCP tool coverage: [docs/WEBUI_TOOL_COVERAGE.md](../docs/WEBUI_TOOL_COVERAGE.md).

## FILE MAP

| Path | Purpose |
|------|---------|
| `src/App.tsx` | Chart workspace shell — toolbar, chart, status, forecast panel |
| `src/main.tsx` | React entry (QueryClient + App) |
| `src/types.ts` | Shared TypeScript types (history, overlays, forecast, models, ready) |
| `src/styles.css` | Tailwind, and classes of our own in its layer for components, so that utilities beside them win |
| **API** | |
| `src/api/client.ts` | Axios client for `/api/v1` (history, tick, forecast, models, health/ready, tools list/invoke) |
| **Components** | |
| `src/components/ApiAuthControl.tsx` | In-memory Bearer token (never persisted) |
| `src/components/ConnectionStatus.tsx` | Non-blocking MT5 readiness chip (`/ready` only) |
| `src/components/ChartToolbar.tsx` | The toolbar above the chart. On phones and tablets, **More** opens a second row |
| `src/components/ToolbarMenu.tsx` | A button with a small window below it (Radix Popover). It stays on the screen, and a click beside it only closes it |
| `src/components/LevelsMenu.tsx` | Which price levels, positions and orders are drawn, and the settings of pivots and support/resistance |
| `src/components/ChartMessages.tsx` | Errors and warnings above the chart |
| `src/components/ChartWorkspaceStatus.tsx` | Empty / loading / error chart surface |
| `src/components/DenoiseModal.tsx` | The filter dialog (Radix Dialog), for the chart and for forecasts |
| `src/components/WorkspacePanelShell.tsx` | Frame of all panels (Radix Dialog): beside the chart, or on phones a sheet over it |
| `src/components/ForecastPanel.tsx` | Drawer/sheet with one tab each for price (`PriceForecastTab.tsx`), volatility (`VolatilityTab.tsx`) and backtest (`BacktestTab.tsx`) |
| `src/components/IdeaPanel.tsx` | Preview-only trade-idea compose + send-to-chart |
| `src/components/RadarPanel.tsx` | Persistent watchlist, with the account and the news above it |
| `src/components/ToolsRunnerPanel.tsx` | Schema-driven discovery + invoke for all MCP tools |
| `src/components/LiveRunNotice.tsx` | What became of the last live order, until the user has seen it |
| `src/components/ModelsBrowser.tsx` | Discoverable `GET /models` list |
| `src/components/OHLCChart.tsx` | lightweight-charts candlestick surface |
| `src/components/fields.tsx` | Labelled fields for all forms: numbers as typed, and one field per parameter of a catalog |
| **Features** | |
| `src/features/chart-workspace/useChartWorkspace.ts` | Workspace state: settings, overlays, messages |
| `src/features/chart-workspace/useBars.ts` | The bars of a chart: newest window, live updates, older pages. Later answers replace earlier ones, and holes are asked for again |
| `src/features/chart-workspace/toolbarMenus.tsx` | Symbol search, timeframe, timezone, filter, and indicators |
| `src/features/chart-workspace/toolbarIcons.tsx` | Toolbar SVG icons |
| **Hooks** | |
| `src/hooks/useForecast.ts` | Methods, pivots, S/R, forecast run, chart overlays |
| `src/hooks/useGeometry.ts` | Confluence, volume-profile, and exposure overlay toggles |
| `src/hooks/useLiveRun.ts` | Sends requests that trade, one at a time and each with its own key. Lives in `App`, so that no closed panel loses an outcome |
| `src/lib/geometryOverlays.ts` | Price-line mapping for idea / confluence / VP / exposure |
| `src/lib/watchlist.ts` | Persist, seed, and reorder the local watchlist |
| `src/hooks/useViewportBreakpoint.ts` | mobile / tablet / desktop from window width |
| **Lib (pure + tests)** | |
| `src/lib/workspaceStatus.ts` | Chart surface status resolution |
| `src/lib/chartMessages.ts` | Which warnings of the server a chart shows: only those that a user can act on |
| `src/lib/connectionStatus.ts` | `/ready` chip resolution |
| `src/lib/compactForecast.ts` / `forecastContracts.ts` | Compact result adapters, disclosures, and method-scoped request contracts |
| `src/lib/overlayParams.ts` | Pivot methods, and which support/resistance settings a user may enter |
| `src/lib/typedText.ts` | Reads what was typed into a field, and says what is wrong with it. Fields keep the text |
| `src/lib/format.ts` / `decimals.ts` | Percent, money and code words in one form everywhere; decimals of prices and indicators |
| `src/lib/radarDisplay.ts` | What a row of the watchlist shows |
| `src/lib/indicatorSpec.ts` | Chart indicator presets, history query, overlay mapping |
| `src/lib/layout.ts` | Breakpoints |
| `src/lib/toolCatalog.ts` | Catalog filter, param form defaults, invoke shaping, result format |
| `src/lib/barClock.ts` | How times and dates of bars are written, on the axis and elsewhere |
| `src/lib/time.ts` / `timeframes.ts` / `storage.ts` | Times in requests and zones, timeframe polling policy, localStorage |
| `src/api/queries.ts` | Queries that several components share |
| `src/api/queryClient.ts` | When failed requests are sent again. Polls use `every(ms)`, which waits longer after a refusal |
| **Tests** | |
| `src/**/*.test.ts` | Pure helpers, without a page |
| `src/**/*.test.tsx` | Panels and the whole page in jsdom, with Testing Library. The first line `// @vitest-environment jsdom` is needed |
| `src/test/page.tsx` | `serve` answers requests without a server and lists them, `renderPage` renders one panel |
| `src/test/workspace.tsx` | `openWorkspace` opens the whole page. `components/__mocks__/OHLCChart.tsx` stands in for the canvas |
| `src/test/fakeChart.ts` | Stands in for `lightweight-charts` and keeps what `OHLCChart` draws |
| `src/test/answers.json` | Real answers of the API. `tests/core/web_api/test_page_answers.py` writes the file anew and fails once if they change; `answers.ts` checks them against `src/types.ts` |

## CONVENTIONS

- **TypeScript strict mode** — avoid `any` casts.
- **PascalCase** filenames for components, `camelCase` for hooks/lib.
- **Tailwind CSS** for styling — no CSS modules.
- **Radix UI** for everything that opens: it moves the focus, handles Escape and clicks outside, and stays on the screen.
- **lightweight-charts** for OHLC rendering.
- **@tanstack/react-query** for server state.
- **Auth token** is memory-only via `setApiToken` — never `localStorage` / `sessionStorage`.
- Prefer pure helpers under `src/lib/` for logic that unit tests can drive without DOM.

## DEV SETUP

```bash
cd webui && npm ci && npm run dev            # Dev server on :5173 (proxies /api → :8000)
cd webui && npm run build                    # Production build → dist/ (base /app/)
cd webui && npm run typecheck                # tsc --noEmit
cd webui && npm test                         # vitest: helpers, panels and the page, without a server
cd webui && npm run test:watch               # vitest watch
```

Vite proxies `/api/*` to `localhost:8000` (FastAPI). Production build is served by FastAPI (`web_api_runtime.py` mounts `webui/dist/` at `/app`). Missing dist → professional enablement response at `/app`, not a silent skip.
