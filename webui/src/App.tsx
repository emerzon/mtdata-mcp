import { useState } from 'react'
import { ChartMessages } from './components/ChartMessages'
import { ChartToolbar, type PanelName } from './components/ChartToolbar'
import { ChartWorkspaceStatusView } from './components/ChartWorkspaceStatus'
import { ForecastPanel } from './components/ForecastPanel'
import { IdeaPanel } from './components/IdeaPanel'
import { LiveRunNotice } from './components/LiveRunNotice'
import { OHLCChart } from './components/OHLCChart'
import { RadarPanel } from './components/RadarPanel'
import { ToolsRunnerPanel } from './components/ToolsRunnerPanel'
import { useChartWorkspace } from './features/chart-workspace/useChartWorkspace'
import { useLiveRun } from './hooks/useLiveRun'
import { useViewportBreakpoint } from './hooks/useViewportBreakpoint'
import { resolveChartWorkspaceStatus } from './lib/workspaceStatus'

export default function App() {
  const [openPanel, setOpenPanel] = useState<PanelName | null>(null)
  const workspace = useChartWorkspace()
  const layoutBreakpoint = useViewportBreakpoint()
  const liveRun = useLiveRun()
  const { symbol, timeframe, bars } = workspace

  const status = resolveChartWorkspaceStatus({
    symbol,
    isInitialLoading: workspace.isInitialLoading,
    barsCount: bars.length,
    historyError: workspace.historyError,
  })
  const panel = (name: PanelName) => ({ open: openPanel === name, onClose: () => setOpenPanel(null), layoutBreakpoint })

  return (
    <div className="flex h-full flex-col overflow-hidden bg-slate-950 text-slate-100">
      <ChartToolbar
        workspace={workspace}
        layoutBreakpoint={layoutBreakpoint}
        openPanel={openPanel}
        onOpen={(name) => setOpenPanel((open) => (open === name ? null : name))}
      />

      <main className="relative flex min-h-0 flex-1">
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

        <section className="relative min-w-0 flex-1" aria-label="Chart" data-chart-surface>
          <OHLCChart
            chart={`${symbol} ${timeframe}`}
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

        <ForecastPanel {...panel('forecast')} workspace={workspace} />
        <IdeaPanel {...panel('idea')} workspace={workspace} />
        <ToolsRunnerPanel {...panel('tools')} symbol={symbol} timeframe={timeframe} live={liveRun} />
      </main>
      <LiveRunNotice run={liveRun} />
    </div>
  )
}
