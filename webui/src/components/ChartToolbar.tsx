import { useState } from 'react'
import { RefreshIcon } from '../features/chart-workspace/toolbarIcons'
import {
  DenoiseSelector,
  IndicatorSelector,
  SymbolSelector,
  TimeframeSelector,
  TimezoneSelector,
} from '../features/chart-workspace/toolbarMenus'
import type { ChartWorkspace } from '../features/chart-workspace/useChartWorkspace'
import type { LayoutBreakpoint } from '../lib/layout'
import { ApiAuthControl } from './ApiAuthControl'
import { ConnectionStatus } from './ConnectionStatus'
import { LevelsMenu } from './LevelsMenu'
import { MenuCheckbox, ToolbarMenu } from './ToolbarMenu'

export type PanelName = 'radar' | 'tools' | 'idea' | 'forecast'

const PANELS: { name: PanelName; label: string; title: string; needsSymbol?: boolean }[] = [
  { name: 'radar', label: 'Watch', title: 'Open the watchlist' },
  { name: 'tools', label: 'Tools', title: 'Browse and run all backend tools' },
  { name: 'idea', label: 'Idea', title: 'Compose a preview-only trade idea', needsSymbol: true },
  { name: 'forecast', label: 'Forecast', title: 'Forecast prices and volatility, and test methods', needsSymbol: true },
]

export function ChartToolbar({ workspace, layoutBreakpoint, openPanel, onOpen }: {
  workspace: ChartWorkspace
  layoutBreakpoint: LayoutBreakpoint
  openPanel: PanelName | null
  onOpen: (panel: PanelName) => void
}) {
  const { symbol, anchor, isLoading, change } = workspace
  const isPhone = layoutBreakpoint === 'mobile'
  const isDesktop = layoutBreakpoint === 'desktop'
  const [moreOpen, setMoreOpen] = useState(false)
  const timezone = <TimezoneSelector value={workspace.timezoneMode} onChange={(timezoneMode) => change({ timezoneMode })} />

  return (
    <header className="flex shrink-0 flex-wrap items-center gap-x-1 gap-y-1 border-b border-slate-800 bg-slate-900 px-2 py-1.5">
      <SymbolSelector value={symbol} onChange={workspace.openSymbol} />
      <TimeframeSelector value={workspace.timeframe} onChange={workspace.openTimeframe} />
      {!isPhone && timezone}
      <button
        type="button"
        className="toolbar-btn min-h-9 min-w-9 justify-center"
        onClick={workspace.reload}
        disabled={!symbol || isLoading}
        title="Reload data"
        aria-label="Reload data"
      >
        <RefreshIcon className={isLoading ? 'animate-spin' : ''} />
      </button>
      <ConnectionStatus />
      {symbol && isDesktop && (
        <span className="px-2 text-xs text-slate-400" title={workspace.barNotes || undefined}>
          {workspace.bars.length} bars
        </span>
      )}
      {anchor !== undefined && (
        <span className="px-2 text-xs text-amber-400">
          Anchor: {workspace.clock.label(anchor)}
          <button
            type="button"
            className="ml-1 px-1.5 py-1 text-slate-300 hover:text-slate-100"
            aria-label="Clear anchor"
            onClick={() => workspace.setAnchor(undefined)}
          >
            ×
          </button>
        </span>
      )}

      <div className="ml-auto flex flex-wrap items-center gap-1">
        {!isDesktop && (
          <button
            type="button"
            className={`toolbar-btn min-h-9 ${moreOpen ? 'text-sky-300' : ''}`}
            aria-expanded={moreOpen}
            onClick={() => setMoreOpen((open) => !open)}
          >
            More
          </button>
        )}
        {(isDesktop || moreOpen) && (
          <div className={`flex flex-wrap items-center gap-1 ${isDesktop ? '' : 'order-last w-full justify-end'}`}>
            {isPhone && timezone}
            <LevelsMenu workspace={workspace} />
            <LinesMenu workspace={workspace} />
            <IndicatorSelector
              value={workspace.indicators}
              disabled={!symbol}
              onChange={workspace.setIndicators}
            />
            <DenoiseSelector
              value={workspace.filter}
              feedback={workspace.denoiseFeedback}
              disabled={!symbol}
              onChange={workspace.setFilter}
            />
            <ApiAuthControl />
          </div>
        )}
        {PANELS.map(({ name, label, title, needsSymbol }) => (
          <button
            key={name}
            type="button"
            className="btn min-h-9 border border-slate-700 bg-slate-800 hover:bg-slate-700 aria-pressed:border-transparent aria-pressed:bg-sky-600"
            aria-pressed={openPanel === name}
            title={title}
            disabled={needsSymbol && !symbol}
            onClick={() => onOpen(name)}
          >
            {label}
          </button>
        ))}
      </div>
    </header>
  )
}

function LinesMenu({ workspace }: { workspace: ChartWorkspace }) {
  const { showBid, showAsk, showLast, hasLast, isLive, change } = workspace
  return (
    <ToolbarMenu name="Lines" active={showBid || showAsk || showLast} disabled={!workspace.symbol} width="w-48">
      <div className="p-1">
        <MenuCheckbox label="Live" checked={isLive} onChange={() => change({ isLive: !isLive })} />
        <div className="my-1 h-px bg-slate-700" />
        <MenuCheckbox label="Bid" checked={showBid} onChange={() => change({ showBid: !showBid })} />
        <MenuCheckbox label="Ask" checked={showAsk} onChange={() => change({ showAsk: !showAsk })} />
        <MenuCheckbox
          label={hasLast ? 'Last trade' : 'Last trade (not sent by the broker)'}
          checked={showLast}
          onChange={() => change({ showLast: !showLast })}
        />
      </div>
    </ToolbarMenu>
  )
}
