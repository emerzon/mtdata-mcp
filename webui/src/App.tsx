import { useState } from 'react'
import { ChartMessages } from './components/ChartMessages'
import { ChartToolbar, type PanelName } from './components/ChartToolbar'
import { ChartWorkspaceStatusView } from './components/ChartWorkspaceStatus'
import { VersionNotice } from './components/ConnectionStatus'
import { ErrorBoundary } from './components/ErrorBoundary'
import { ForecastPanel } from './components/ForecastPanel'
import { IdeaPanel } from './components/IdeaPanel'
import { LiveRunNotice } from './components/LiveRunNotice'
import { OHLCChart } from './components/OHLCChart'
import { RadarPanel } from './components/RadarPanel'
import { ToolsRunnerPanel } from './components/ToolsRunnerPanel'
import { useChartWorkspace } from './features/chart-workspace/useChartWorkspace'
import { useLiveRun, type LiveRun } from './hooks/useLiveRun'
import { useViewportBreakpoint } from './hooks/useViewportBreakpoint'
import { resolveChartWorkspaceStatus } from './lib/workspaceStatus'

export default function App() {
  // Above the rest: whatever breaks there, the outcome of an order stays on the screen.
  const liveRun = useLiveRun()
  return (
    <>
      <ErrorBoundary name="This page">
        <Workspace liveRun={liveRun} />
      </ErrorBoundary>
      <LiveRunNotice run={liveRun} />
    </>
  )
}

function Workspace({ liveRun }: { liveRun: LiveRun }) {
  const [openPanel, setOpenPanel] = useState<PanelName | null>(null)
  const workspace = useChartWorkspace()
  const layoutBreakpoint = useViewportBreakpoint()
  const { symbol, timeframe, bars } = workspace
  const chart = `${symbol} ${timeframe}`

  const status = resolveChartWorkspaceStatus({
    symbol,
    isInitialLoading: workspace.isInitialLoading,
    barsCount: bars.length,
    historyError: workspace.historyError,
  })
  const panel = (name: PanelName) => ({ open: openPanel === name, onClose: () => setOpenPanel(null), layoutBreakpoint })

  return (
    <div className="flex h-full flex-col overflow-hidden bg-slate-950 text-slate-100">
      <VersionNotice />
      <ChartToolbar
        workspace={workspace}
        layoutBreakpoint={layoutBreakpoint}
        openPanel={openPanel}
        onOpen={(name) => setOpenPanel((open) => (open === name ? null : name))}
      />

      <main className="relative flex min-h-0 flex-1">
        <ErrorBoundary name="The watchlist" retryOn={openPanel}>
          <RadarPanel
            {...panel('radar')}
            symbol={symbol}
            onSelectSymbol={workspace.openSymbol}
            onComposeIdea={(name) => {
              workspace.openSymbol(name)
              workspace.idea.compose(name)
              setOpenPanel('idea')
            }}
          />
        </ErrorBoundary>

        <section className="@container relative min-w-0 flex-1" aria-label="Chart" data-chart-surface>
          <ErrorBoundary name="The chart" retryOn={chart}>
            <OHLCChart
              chart={chart}
              data={bars}
              decimals={workspace.decimals}
              onAnchor={workspace.setAnchor}
              onStartReached={workspace.loadOlder}
              startNote={
                workspace.isLoadingOlder
                  ? 'Loading older bars…'
                  : workspace.isComplete ? 'Start of the available history' : undefined
              }
              anchorTime={workspace.anchor}
              overlays={workspace.chartOverlays}
              priceLines={workspace.priceLines}
              clock={workspace.clock}
            />
          </ErrorBoundary>
          {status.kind === 'ready' && (
            <ChartMessages
              errors={workspace.workspaceErrors}
              warnings={workspace.workspaceWarnings}
              notes={workspace.workspaceNotes}
            />
          )}
          {workspace.forecastCheck && (
            <p className="pointer-events-none absolute bottom-16 left-3 z-10 max-w-lg rounded bg-slate-900/90 px-2 py-1 text-xs text-slate-200">
              {workspace.forecastCheck}
            </p>
          )}
          <ChartWorkspaceStatusView status={status} onReload={workspace.reload} />
        </section>

        <ErrorBoundary name="The forecast panel" retryOn={openPanel}>
          <ForecastPanel {...panel('forecast')} workspace={workspace} />
        </ErrorBoundary>
        <ErrorBoundary name="The idea panel" retryOn={openPanel}>
          <IdeaPanel {...panel('idea')} workspace={workspace} />
        </ErrorBoundary>
        <ErrorBoundary name="The tools panel" retryOn={openPanel}>
          <ToolsRunnerPanel {...panel('tools')} symbol={symbol} timeframe={timeframe} live={liveRun} />
        </ErrorBoundary>
      </main>
    </div>
  )
}
