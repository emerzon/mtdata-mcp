import { useState } from 'react'
import { Tabs } from 'radix-ui'
import { forecastVolatility, runBacktest } from '../api/client'
import type { ChartWorkspace } from '../features/chart-workspace/useChartWorkspace'
import { useRun } from '../hooks/useRun'
import type { LayoutBreakpoint } from '../lib/layout'
import { BACKTEST_FORM, BacktestTab } from './BacktestTab'
import { PriceForecastTab } from './PriceForecastTab'
import { VOLATILITY_FORM, VolatilityTab } from './VolatilityTab'
import { WorkspacePanelShell } from './WorkspacePanelShell'

const TABS = [['price', 'Price'], ['volatility', 'Volatility'], ['backtest', 'Backtest']] as const

export function ForecastPanel({ open, onClose, workspace, layoutBreakpoint }: {
  open: boolean
  onClose: () => void
  workspace: ChartWorkspace
  layoutBreakpoint?: LayoutBreakpoint
}) {
  // Forms and results stay here while the panel is closed or shows another tab.
  const [volatilityForm, setVolatilityForm] = useState(VOLATILITY_FORM)
  const [backtestForm, setBacktestForm] = useState(BACKTEST_FORM)
  const [tab, setTab] = useState('price')
  const volatility = useRun('volatility', forecastVolatility, workspace)
  const backtest = useRun('backtest', runBacktest, workspace)

  return (
    <Tabs.Root className="contents" value={tab} onValueChange={setTab}>
      <WorkspacePanelShell
        open={open}
        onClose={onClose}
        layoutBreakpoint={layoutBreakpoint}
        label="Forecast panel"
        closeLabel="Close forecast panel"
        header={
          <Tabs.List className="flex flex-wrap gap-1" aria-label="Kind of forecast">
            {TABS.map(([value, label]) => (
              <Tabs.Trigger
                key={value}
                value={value}
                className="min-h-9 rounded px-3 py-1.5 text-xs font-medium text-slate-300 hover:bg-slate-800 data-[state=active]:bg-sky-600 data-[state=active]:text-white"
              >
                {label}
              </Tabs.Trigger>
            ))}
          </Tabs.List>
        }
      >
        <Tabs.Content value="price">
          <PriceForecastTab key={`${workspace.symbol} ${workspace.timeframe}`} workspace={workspace} />
        </Tabs.Content>
        <Tabs.Content value="volatility">
          <VolatilityTab workspace={workspace} form={volatilityForm} onForm={setVolatilityForm} run={volatility} />
        </Tabs.Content>
        <Tabs.Content value="backtest">
          <BacktestTab workspace={workspace} form={backtestForm} onForm={setBacktestForm} run={backtest} />
        </Tabs.Content>
      </WorkspacePanelShell>
    </Tabs.Root>
  )
}
