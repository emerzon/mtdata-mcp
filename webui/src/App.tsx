import { useMemo, useState } from 'react'
import { OHLCChart } from './components/OHLCChart'
import { ChartMessages } from './components/ChartMessages'
import { ChartToolbar, type PanelName } from './components/ChartToolbar'
import { ChartWorkspaceStatusView } from './components/ChartWorkspaceStatus'
import { ForecastPanel } from './components/ForecastPanel'
import { IdeaPanel } from './components/IdeaPanel'
import { LiveRunNotice } from './components/LiveRunNotice'
import { RadarPanel } from './components/RadarPanel'
import { ToolsRunnerPanel } from './components/ToolsRunnerPanel'
import { useChartWorkspace } from './features/chart-workspace/useChartWorkspace'
import { useLiveRun } from './hooks/useLiveRun'
import { useViewportBreakpoint } from './hooks/useViewportBreakpoint'
import { resolveChartWorkspaceStatus } from './lib/workspaceStatus'

export default function App() {
  const [activePanel, setActivePanel] = useState<PanelName | null>(null)
  const [ideaAutoKey, setIdeaAutoKey] = useState(0)
  const workspace = useChartWorkspace()
  const layoutBreakpoint = useViewportBreakpoint()
  const liveRun = useLiveRun()

  const chartStatus = useMemo(
    () =>
      resolveChartWorkspaceStatus({
        symbol: workspace.symbol,
        isLoading: workspace.isFetching || workspace.isLoadingMore,
        isInitialLoading: workspace.isInitialHistoryLoading,
        barsCount: workspace.bars.length,
        historyError: workspace.historyErrorMessage,
      }),
    [
      workspace.bars.length,
      workspace.historyErrorMessage,
      workspace.isFetching,
      workspace.isInitialHistoryLoading,
      workspace.isLoadingMore,
      workspace.symbol,
    ]
  )

  const close = () => setActivePanel(null)

  return (
    <div className="flex h-full flex-col overflow-hidden bg-slate-950 text-slate-100">
      <ChartToolbar
        workspace={workspace}
        isLoading={workspace.isFetching || workspace.isLoadingMore}
        layoutBreakpoint={layoutBreakpoint}
        openPanel={activePanel}
        onOpen={(panel) => setActivePanel((open) => (open === panel ? null : panel))}
      />

      <main className="relative flex min-h-0 flex-1">
        <RadarPanel
          open={activePanel === 'radar'}
          onClose={close}
          symbol={workspace.symbol}
          onSelectSymbol={workspace.handleSymbolChange}
          onComposeIdea={(name) => {
            workspace.handleSymbolChange(name)
            setIdeaAutoKey((value) => value + 1)
            setActivePanel('idea')
          }}
          layoutBreakpoint={layoutBreakpoint}
        />

        <section className="relative min-w-0 flex-1" aria-label="Chart" data-chart-surface>
          <OHLCChart
            chart={`${workspace.symbol} ${workspace.timeframe}`}
            data={workspace.bars}
            decimals={workspace.decimals}
            onAnchor={workspace.handleAnchorSelect}
            onStartReached={workspace.loadOlder}
            startNote={
              workspace.isLoadingMore
                ? 'Loading older bars…'
                : workspace.isComplete ? 'Start of the available history' : undefined
            }
            anchorTime={workspace.anchor}
            overlays={workspace.chartOverlays}
            priceLines={workspace.priceLines}
            clock={workspace.clock}
          />
          {chartStatus.kind === 'ready' && (
            <ChartMessages
              errors={workspace.workspaceErrors}
              warnings={workspace.workspaceWarnings}
              notes={workspace.workspaceNotes}
            />
          )}
          {workspace.metrics && (
            <div className="pointer-events-none absolute bottom-10 left-16 z-10 flex flex-wrap gap-2">
              <MetricBadge label="n" value={String(workspace.metrics.overlap)} />
              <MetricBadge label="MAE" value={workspace.metrics.mae.toFixed(4)} />
              <MetricBadge label="MAPE" value={`${workspace.metrics.mape.toFixed(1)}%`} />
              <MetricBadge label="RMSE" value={workspace.metrics.rmse.toFixed(4)} />
              <MetricBadge
                label="Dir"
                value={workspace.metrics.dirAcc == null ? '—' : `${workspace.metrics.dirAcc.toFixed(0)}%`}
                variant={
                  workspace.metrics.dirAcc == null
                    ? 'default'
                    : workspace.metrics.dirAcc >= 60
                      ? 'success'
                      : workspace.metrics.dirAcc >= 50
                        ? 'warning'
                        : 'error'
                }
              />
            </div>
          )}
          <ChartWorkspaceStatusView status={chartStatus} onReload={workspace.reload} />
        </section>

        <ForecastPanel
          open={activePanel === 'forecast'}
          onClose={close}
          symbol={workspace.symbol}
          timeframe={workspace.timeframe}
          anchor={workspace.anchor}
          onResult={workspace.handleForecastResult}
          layoutBreakpoint={layoutBreakpoint}
        />
        <IdeaPanel
          open={activePanel === 'idea'}
          onClose={close}
          symbol={workspace.symbol}
          timeframe={workspace.timeframe}
          onIdea={workspace.handleIdeaResult}
          layoutBreakpoint={layoutBreakpoint}
          autoComposeKey={ideaAutoKey || undefined}
        />
        <ToolsRunnerPanel
          open={activePanel === 'tools'}
          onClose={close}
          layoutBreakpoint={layoutBreakpoint}
          symbol={workspace.symbol}
          timeframe={workspace.timeframe}
          live={liveRun}
        />
      </main>
      <LiveRunNotice run={liveRun} />
    </div>
  )
}

function MetricBadge({
  label,
  value,
  variant = 'default',
}: {
  label: string
  value: string
  variant?: 'default' | 'success' | 'warning' | 'error'
}) {
  const colors = {
    default: 'bg-slate-800/90 text-slate-300 border-slate-700',
    success: 'bg-emerald-950/90 text-emerald-300 border-emerald-800',
    warning: 'bg-amber-950/90 text-amber-300 border-amber-800',
    error: 'bg-rose-950/90 text-rose-300 border-rose-800',
  }
  return (
    <div className={`px-2 py-1 rounded border text-xs font-medium backdrop-blur-sm ${colors[variant]}`}>
      <span className="text-slate-500 mr-1">{label}</span>
      {value}
    </div>
  )
}
