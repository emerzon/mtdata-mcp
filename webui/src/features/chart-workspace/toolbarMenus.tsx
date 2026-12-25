import { useEffect, useState } from 'react'
import { keepPreviousData, useQuery } from '@tanstack/react-query'
import { getErrorMessage, searchInstruments } from '../../api/client'
import { timeframeCatalogQuery } from '../../api/queries'
import { DenoiseModal } from '../../components/DenoiseModal'
import { MenuCheckbox, ToolbarMenu } from '../../components/ToolbarMenu'
import type { ChartDenoiseFeedback } from '../../lib/historyFeedback'
import {
  CHART_INDICATOR_IDS,
  DEFAULT_CHART_INDICATORS,
  SAMPLE_TRADE_INDICATORS,
  chartIndicatorsActive,
  type ChartIndicatorId,
  type ChartIndicatorSelection,
} from '../../lib/indicatorSpec'
import { loadJSON } from '../../lib/storage'
import type { DenoiseSpecUI } from '../../types'
import { ChevronDown, IndicatorIcon } from './toolbarIcons'
import type { TimezoneMode } from './useChartWorkspace'

export function SymbolSelector({ value, onChange }: { value: string; onChange: (value: string) => void }) {
  return (
    <ToolbarMenu
      name="Symbol"
      button={<span className={value ? 'font-medium text-slate-100' : 'text-slate-400'}>{value || 'Symbol'}</span>}
      width="w-72"
    >
      {(close) => (
        <SymbolSearch
          value={value}
          onSelect={(symbol) => {
            onChange(symbol)
            close()
          }}
        />
      )}
    </ToolbarMenu>
  )
}

const SEARCH_PAUSE_MS = 200

function SymbolSearch({ value, onSelect }: { value: string; onSelect: (value: string) => void }) {
  const [text, setText] = useState('')
  const [search, setSearch] = useState('')
  // Enter can come before the hits for what was typed.
  const [entered, setEntered] = useState(false)

  useEffect(() => {
    const timer = setTimeout(() => setSearch(text.trim()), SEARCH_PAUSE_MS)
    return () => clearTimeout(timer)
  }, [text])

  const { data, error, isFetching, isPlaceholderData } = useQuery({
    queryKey: ['instruments', search],
    queryFn: ({ signal }) => searchInstruments(search, 50, signal),
    enabled: Boolean(search),
    placeholderData: keepPreviousData,
  })
  const recent = (loadJSON<string[]>('recent_symbols') ?? []).map((symbol) => ({ symbol, description: 'Recent' }))
  const items = search ? data ?? [] : recent
  const isCurrent = search === text.trim() && (!search || (data !== undefined && !isPlaceholderData))
  const wanted = items.find((item) => item.symbol.toLowerCase() === search.toLowerCase()) ?? items[0]

  useEffect(() => {
    if (!entered || !isCurrent) return
    setEntered(false)
    if (wanted) onSelect(wanted.symbol)
  }, [entered, isCurrent, onSelect, wanted])

  return (
    <>
      <input
        className="w-full border-b border-slate-700 bg-slate-800 px-3 py-2 text-sm text-slate-200 focus:outline-none"
        placeholder="Search instruments..."
        aria-label="Search instruments"
        value={text}
        onChange={(event) => {
          setText(event.target.value)
          setEntered(false)
        }}
        onKeyDown={(event) => {
          if (event.key === 'Enter') setEntered(true)
        }}
      />
      <div className="max-h-64 overflow-y-auto">
        {items.map((item) => (
          <button
            key={item.symbol}
            type="button"
            className={`w-full px-3 py-2 text-left text-sm hover:bg-slate-800 ${
              item.symbol === value ? 'bg-slate-800 text-sky-400' : 'text-slate-300'
            }`}
            onClick={() => onSelect(item.symbol)}
          >
            <span className="font-medium">{item.symbol}</span>
            {item.description && <span className="ml-2 text-xs text-slate-400">{item.description}</span>}
          </button>
        ))}
        {error && <p className="px-3 py-4 text-sm text-rose-400">Instrument search failed: {getErrorMessage(error)}</p>}
        {!error && items.length === 0 && (
          <p className="px-3 py-4 text-sm text-slate-400">
            {isFetching || !isCurrent ? 'Searching...' : search ? 'No instruments found' : 'No recent instruments'}
          </p>
        )}
      </div>
    </>
  )
}

const SELECT = 'toolbar-btn min-h-9 cursor-pointer bg-transparent [&>option]:bg-slate-900'

export function TimeframeSelector({ value, onChange }: { value: string; onChange: (value: string) => void }) {
  const { data } = useQuery(timeframeCatalogQuery)
  return (
    <select className={SELECT} aria-label="Timeframe" value={value} onChange={(event) => onChange(event.target.value)}>
      {(data?.timeframes ?? [value]).map((timeframe) => <option key={timeframe}>{timeframe}</option>)}
    </select>
  )
}

export function TimezoneSelector({ value, onChange }: { value: TimezoneMode; onChange: (value: TimezoneMode) => void }) {
  return (
    <select
      className={SELECT}
      aria-label="Timezone"
      value={value}
      onChange={(event) => onChange(event.target.value as TimezoneMode)}
    >
      <option value="local">Local</option>
      <option value="server">Exchange</option>
      <option value="utc">UTC</option>
    </select>
  )
}

const FILTER_STATES: Record<ChartDenoiseFeedback['state'], { mark: string; color: string }> = {
  off: { mark: '', color: '' },
  pending: { mark: '', color: 'text-amber-400' },
  applied: { mark: ' ✓', color: 'text-emerald-400' },
  skipped: { mark: ' !', color: 'text-rose-400' },
  failed: { mark: ' !', color: 'text-rose-400' },
}

export function DenoiseSelector({
  value,
  feedback,
  disabled,
  onChange,
}: {
  value?: DenoiseSpecUI
  feedback: ChartDenoiseFeedback
  disabled: boolean
  onChange: (value?: DenoiseSpecUI) => void
}) {
  const [open, setOpen] = useState(false)
  const { mark, color } = FILTER_STATES[feedback.state]
  return (
    <>
      <button
        type="button"
        className={`toolbar-btn min-h-9 ${color}`}
        onClick={() => setOpen(true)}
        disabled={disabled}
        title={feedback.title}
        aria-haspopup="dialog"
      >
        Filter{mark}
        <ChevronDown />
      </button>
      <DenoiseModal open={open} title="Chart filter" value={value} onClose={() => setOpen(false)} onApply={onChange} />
    </>
  )
}

const INDICATOR_LABELS: Record<ChartIndicatorId, string> = {
  ema20: 'EMA 20',
  ema50: 'EMA 50',
  rsi14: 'RSI 14',
  macd: 'MACD',
  volume: 'Volume',
}

export function IndicatorSelector({
  value,
  disabled,
  onChange,
}: {
  value: ChartIndicatorSelection
  disabled: boolean
  onChange: (value: ChartIndicatorSelection) => void
}) {
  const preset = 'flex-1 rounded border border-slate-700 px-2 py-1.5 text-xs text-slate-200 hover:bg-slate-800'
  return (
    <ToolbarMenu
      name="Indicators"
      button={<><IndicatorIcon /> Indicators</>}
      active={chartIndicatorsActive(value)}
      disabled={disabled}
    >
      <div className="flex gap-2 border-b border-slate-800 px-3 py-2">
        <button type="button" className={preset} onClick={() => onChange({ ...SAMPLE_TRADE_INDICATORS })}>
          Sample trade
        </button>
        <button type="button" className={preset} onClick={() => onChange({ ...DEFAULT_CHART_INDICATORS })}>
          Clear
        </button>
      </div>
      <div className="py-1">
        {CHART_INDICATOR_IDS.map((id) => (
          <MenuCheckbox
            key={id}
            label={INDICATOR_LABELS[id]}
            checked={value[id]}
            onChange={() => onChange({ ...value, [id]: !value[id] })}
          />
        ))}
      </div>
      <p className="border-t border-slate-800 px-3 py-2 text-[11px] text-slate-400">
        Lines and panes are for research, not trade signals. Volume on FX is usually tick volume only.
      </p>
    </ToolbarMenu>
  )
}
