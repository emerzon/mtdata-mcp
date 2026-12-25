import { useEffect, useState } from 'react'
import type { ForecastPayload } from '../types'
import type { LayoutBreakpoint } from '../lib/layout'
import { BacktestTab } from './BacktestTab'
import { PriceForecastTab } from './PriceForecastTab'
import { VolatilityTab } from './VolatilityTab'
import { WorkspacePanelShell } from './WorkspacePanelShell'


type Props = {
  open: boolean
  onClose: () => void
  symbol: string
  timeframe: string
  anchor?: number
  onResult: (res: ForecastPayload | null) => void
  layoutBreakpoint?: LayoutBreakpoint
}

type Tab = 'forecast' | 'volatility' | 'backtest'

export function ForecastPanel({
  open,
  onClose,
  symbol,
  timeframe,
  anchor,
  onResult,
  layoutBreakpoint = 'desktop',
}: Props) {
  const [tab, setTab] = useState<Tab>('forecast')
  const [denoiseOpen, setDenoiseOpen] = useState(false)

  useEffect(() => {
    if (!open) setDenoiseOpen(false)
  }, [open])

  return (
    <WorkspacePanelShell
      open={open}
      onClose={onClose}
      layoutBreakpoint={layoutBreakpoint}
      label="Forecast panel"
      dismissLabel="Dismiss forecast panel"
      closeLabel="Close forecast panel"
      dismissEnabled={!denoiseOpen}
      header={
        <div className="flex gap-1 flex-wrap">
          {(['forecast', 'volatility', 'backtest'] as Tab[]).map((item) => (
            <button
              key={item}
              className={`px-3 py-1.5 min-h-9 text-xs font-medium rounded ${
                tab === item ? 'bg-sky-600 text-white' : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800'
              }`}
              onClick={() => {
                setTab(item)
                setDenoiseOpen(false)
              }}
            >
              {item === 'forecast' ? 'Price' : item === 'volatility' ? 'Volatility' : 'Backtest'}
            </button>
          ))}
        </div>
      }
    >
      {tab === 'forecast' && (
        <PriceForecastTab
          key={`${symbol}:${timeframe}`}
          symbol={symbol}
          timeframe={timeframe}
          anchor={anchor}
          onResult={onResult}
          denoiseOpen={denoiseOpen}
          onDenoiseOpenChange={setDenoiseOpen}
        />
      )}
      {tab === 'volatility' && <VolatilityTab symbol={symbol} timeframe={timeframe} anchor={anchor} />}
      {tab === 'backtest' && (
        <BacktestTab
          symbol={symbol}
          timeframe={timeframe}
          denoiseOpen={denoiseOpen}
          onDenoiseOpenChange={setDenoiseOpen}
        />
      )}
    </WorkspacePanelShell>
  )
}
