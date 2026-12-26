# webui/ — React Frontend

React + Vite + Tailwind single-page app for chart visualization and forecast interaction. Proxies to FastAPI backend on `:8000`. Product goal: [docs/WEBUI_GOAL.md](../docs/WEBUI_GOAL.md). REST coverage: [docs/WEBUI_API_COVERAGE.md](../docs/WEBUI_API_COVERAGE.md). Full MCP tool coverage: [docs/WEBUI_TOOL_COVERAGE.md](../docs/WEBUI_TOOL_COVERAGE.md).

## FILE MAP

| Path | Purpose |
|------|---------|
| `src/App.tsx` | The page: toolbar, chart and panels. The last live order stands above all of it, so that no error elsewhere removes its outcome |
| `src/main.tsx` | React entry (QueryClient + App) |
| `src/types.ts` | Requests, and those fields of the answers that the page reads |
| `src/styles.css` | Tailwind, and classes of our own in its layer for components, so that utilities beside them win |
| **API** | |
| `src/api/client.ts` | Axios client for `/api/v1` (history, tick, forecast, models, health/ready, tools list/invoke) |
| **Components** | |
| `src/components/ApiAuthControl.tsx` | In-memory Bearer token (never persisted) |
| `src/components/ConnectionStatus.tsx` | Chip for the connection (`/ready`), and the line for a page and a server of different versions (`/health`) |
| `src/components/ChartToolbar.tsx` | The toolbar above the chart. On phones and tablets, **More** opens a second row |
| `src/components/ToolbarMenu.tsx` | A button with a small window below it (Radix Popover). It stays on the screen, and a click beside it only closes it |
| `src/components/LevelsMenu.tsx` | Which price levels, positions and orders are drawn, and the settings of pivots and support/resistance |
| `src/components/ChartMessages.tsx` | Errors and warnings above the chart |
| `src/components/ChartWorkspaceStatus.tsx` | Empty / loading / error chart surface |
| `src/components/DenoiseModal.tsx` | The filter dialog (Radix Dialog), for the chart and for forecasts |
| `src/components/WorkspacePanelShell.tsx` | Frame of all panels (Radix Dialog): beside the chart, or on phones a sheet over it |
| `src/components/ErrorBoundary.tsx` | Around the page, the chart and each panel: says what cannot be shown and why, tries again, or deletes the stored settings |
| `src/components/ForecastPanel.tsx` | One tab each for price (`PriceForecastTab.tsx`), volatility (`VolatilityTab.tsx`) and backtest (`BacktestTab.tsx`). Keeps the forms and results of closed tabs |
| `src/components/ResultFeedbackPanel.tsx` | Heading, summary and errors of results |
| `src/components/IdeaPanel.tsx` | Form and result of a trade idea: the decision first, then prices, costs and odds of each side |
| `src/components/RadarPanel.tsx` | Persistent watchlist, with the account and the news above it |
| `src/components/ToolsRunnerPanel.tsx` | List of all MCP tools, a form for each from its JSON Schema, previews and live runs |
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
| `src/hooks/useRun.ts` | A request that a button starts: forecast, volatility, backtest, idea. The result stays until the next one ends, and belongs to one chart |
| `src/hooks/useLevels.ts` | All price levels. A switch stays on, and levels are read again when a bar closes |
| `src/hooks/useChartSettings.ts` / `useForecastSettings.ts` / `useStoredFilter.ts` | What the browser remembers, checked when it is read |
| `src/hooks/useIdea.ts` | The form of the Idea panel, which the watchlist uses as well |
| `src/hooks/useLiveRun.ts` | Sends requests that trade, one at a time and each with its own key. The key stays the same until the outcome is clear, and a refusal to answer is none. Lives in `App`, so that no closed panel loses an outcome |
| `src/hooks/useViewportBreakpoint.ts` | mobile / tablet / desktop from window width |
| **Lib (pure + tests)** | |
| `src/lib/geometryOverlays.ts` / `chartPriceLines.ts` | Levels, ideas, positions, orders and quotes as price lines |
| `src/lib/historyBars.ts` | Merges older and newer bars |
| `src/lib/denoiseSpec.ts` / `historyFeedback.ts` | The filter in a request, and what the answer says about it |
| `src/lib/watchlist.ts` | Persist, seed, and reorder the local watchlist |
| `src/lib/workspaceStatus.ts` | Chart surface status resolution |
| `src/lib/chartMessages.ts` | Which warnings of the server a chart shows: only those that a user can act on. One note, which does not change at each update, says since when no new prices come |
| `src/lib/connectionStatus.ts` | What the answer of `/ready` means |
| `src/lib/authSession.ts` | Changes the token, and asks for everything again |
| `src/lib/compactForecast.ts` | Curves, summary and check of a forecast, and the verdict of a backtest |
| `src/lib/forecastContracts.ts` | The forecast forms: defaults, limits, stored settings, and the requests that they make |
| `src/lib/volatilityContracts.ts` | Request and result of the volatility tab |
| `src/lib/overlayParams.ts` | Methods and periods of pivots, and which support/resistance settings a user may enter |
| `src/lib/typedText.ts` | Reads what was typed into a field, and says what is wrong with it. Fields keep the text |
| `src/lib/format.ts` / `decimals.ts` | Percent, money and code words in one form everywhere; decimals of prices and indicators |
| `src/lib/radarDisplay.ts` | What a row of the watchlist shows |
| `src/lib/indicatorSpec.ts` | Chart indicator presets, history query, overlay mapping |
| `src/lib/layout.ts` | Breakpoints |
| `src/lib/toolCatalog.ts` | The list of tools, and JSON Schema as fields of a form |
| `src/lib/barClock.ts` | How times and dates of bars are written, on the axis and elsewhere |
| `src/lib/time.ts` / `timeframes.ts` | Times in requests and zones, timeframe polling policy |
| `src/lib/storage.ts` | localStorage. Anything can stand there, so it returns `unknown` or checks the shape, and settings keep only what differs from the preset |
| `src/api/queries.ts` | Queries that several components share |
| `src/api/queryClient.ts` | When failed requests are sent again. Polls use `every(ms)`, which waits longer after a refusal, and what is read only now and then `untilAnswered` |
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
- **@tanstack/react-query** for server state. No request handling of our own in components: use a query, `useRun` or `useLiveRun`.
- **Forms** keep what is typed as text (`fields.tsx`), and `typedText.ts` reads it when a request is built.
- **Auth token** is memory-only via `setApiToken` — never `localStorage` / `sessionStorage`.
- Prefer pure helpers under `src/lib/` for logic that unit tests can drive without DOM.

## DEV SETUP

```bash
cd webui && npm ci && npm run dev            # Dev server on :5173 (proxies /api → :8000)
cd webui && npm run build                    # Production build → dist/ (base /app/)
cd webui && npm run typecheck                # tsc --noEmit
cd webui && npm test                         # vitest: helpers, panels and the page, without a server (Node 22.22.2, 24.15 or newer, for jsdom)
cd webui && npm run test:watch               # vitest watch
```

Vite proxies `/api/*` to `localhost:8000` (FastAPI). Production build is served by FastAPI (`web_api_runtime.py` mounts `webui/dist/` at `/app`). Missing dist → professional enablement response at `/app`, not a silent skip.
