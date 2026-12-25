import { useEffect, useMemo, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { getErrorMessage, getNews, getRadar, getSessionStrip } from '../api/client'
import type { LayoutBreakpoint } from '../lib/layout'
import { WorkspacePanelShell } from './WorkspacePanelShell'
import { loadJSON, saveJSON } from '../lib/storage'
import {
  WATCHLIST_MAX,
  WATCHLIST_STORAGE_KEY,
  addWatchlistSymbol,
  moveWatchlistSymbol,
  normalizeWatchlist,
  removeWatchlistSymbol,
} from '../lib/watchlist'
import { outputWarningMessage } from '../lib/compactForecast'
import {
  newsAge,
  newsHighlights,
  radarDisplayPrice,
  radarFailuresByName,
  radarMissingSymbolSet,
  radarPriceIsOld,
  radarQuoteUnusable,
  radarRowsByName,
} from '../lib/radarDisplay'

type Props = {
  open: boolean
  onClose: () => void
  symbol: string
  timeframe: string
  onSelectSymbol: (symbol: string) => void
  onComposeIdea: (symbol: string) => void
  layoutBreakpoint?: LayoutBreakpoint
}

function formatChange(value: number | undefined): string {
  if (typeof value !== 'number' || !Number.isFinite(value)) return '—'
  const sign = value > 0 ? '+' : ''
  return `${sign}${value.toFixed(2)}%`
}

function formatPrice(value: number | undefined): string {
  if (typeof value !== 'number' || !Number.isFinite(value)) return '—'
  return String(value)
}

export function RadarPanel({
  open,
  onClose,
  symbol,
  timeframe,
  onSelectSymbol,
  onComposeIdea,
  layoutBreakpoint = 'desktop',
}: Props) {
  const [watchlist, setWatchlist] = useState<string[]>(() =>
    normalizeWatchlist(loadJSON<string[]>(WATCHLIST_STORAGE_KEY))
  )
  const [draft, setDraft] = useState('')

  const persist = (next: string[]) => {
    setWatchlist(next)
    saveJSON(WATCHLIST_STORAGE_KEY, next)
  }

  const symbolsKey = watchlist.join(',')
  const radarQuery = useQuery({
    queryKey: ['radar', symbolsKey || 'seed', timeframe],
    queryFn: () =>
      getRadar({
        symbols: watchlist.length > 0 ? symbolsKey : undefined,
        timeframe,
        rank_by: 'watchlist',
        limit: WATCHLIST_MAX,
      }),
    enabled: open,
    refetchInterval: 20_000,
  })

  useEffect(() => {
    if (watchlist.length > 0 || !radarQuery.data?.rows?.length) return
    const symbols = radarQuery.data.rows.map((row) => row.symbol).filter(Boolean)
    const last = symbol || loadJSON<string>('last_symbol') || undefined
    persist(normalizeWatchlist(last ? [last, ...symbols] : symbols))
  }, [radarQuery.data, symbol, watchlist.length])
  const sessionQuery = useQuery({
    queryKey: ['session-strip', symbol],
    queryFn: () => getSessionStrip(symbol || undefined),
    enabled: open,
    refetchInterval: 60_000,
  })
  // Each request loads pages of news websites, so ask rarely, and not again at once after a failure.
  const newsQuery = useQuery({
    queryKey: ['news', symbol],
    queryFn: () => getNews(symbol || undefined),
    enabled: open,
    staleTime: 10 * 60_000,
    refetchInterval: 10 * 60_000,
    retry: false,
  })

  const rowsByName = useMemo(() => radarRowsByName(radarQuery.data), [radarQuery.data])
  const failuresByName = useMemo(() => radarFailuresByName(radarQuery.data), [radarQuery.data])
  const missingSymbols = useMemo(
    () => radarMissingSymbolSet(radarQuery.data?.missing_symbols),
    [radarQuery.data?.missing_symbols]
  )
  const radarWarnings = useMemo(
    () => (radarQuery.data?.warnings ?? []).map(outputWarningMessage),
    [radarQuery.data?.warnings]
  )

  const session = sessionQuery.data

  return (
    <WorkspacePanelShell
      open={open}
      onClose={onClose}
      layoutBreakpoint={layoutBreakpoint}
      side="left"
      label="Watchlist radar"
      dismissLabel="Dismiss watchlist"
      closeLabel="Close watchlist"
      header={
        <div>
          <h2 className="text-sm font-medium text-slate-100">Watchlist</h2>
          <p className="text-[11px] text-slate-500">Activity on your list, not opportunity.</p>
        </div>
      }
      bodyClassName="flex-1 overflow-y-auto overscroll-contain min-h-0"
    >
          <div className="px-4 py-3 border-b border-slate-800 space-y-1 text-[11px] text-slate-400">
            {session?.account && (
              <div>
                {session.account.server ?? 'Account'}
                {session.account.equity != null && (
                  <span className="ml-2 text-slate-200">
                    {session.account.equity}
                    {session.account.currency ? ` ${session.account.currency}` : ''}
                  </span>
                )}
                {session.exposure_count != null && (
                  <span className="ml-2">open {session.exposure_count}</span>
                )}
              </div>
            )}
            {session?.market_status?.status && (
              <div>Session {session.market_status.status}</div>
            )}
            {session?.failed_sections?.account && (
              <div title={session.failed_sections.account}>Account unavailable</div>
            )}
            {newsQuery.error && <div title={getErrorMessage(newsQuery.error)}>News unavailable</div>}
            {newsHighlights(newsQuery.data?.items ?? []).map((item) => (
              <div key={item.title} className="truncate text-slate-500">
                {newsAge(item) && <span className="mr-2 text-slate-400">{newsAge(item)}</span>}
                {item.title}
              </div>
            ))}
          </div>

          <form
            className="flex gap-2 px-4 py-3 border-b border-slate-800"
            onSubmit={(event) => {
              event.preventDefault()
              if (!draft.trim()) return
              persist(addWatchlistSymbol(watchlist, draft))
              setDraft('')
            }}
          >
            <input
              className="flex-1 bg-slate-800 text-slate-200 text-xs rounded px-2 py-1.5 border border-slate-700"
              value={draft}
              placeholder="Add symbol"
              onChange={(event) => setDraft(event.target.value)}
            />
            <button type="submit" className="text-xs px-2 py-1 rounded border border-slate-700 text-slate-300">
              Add
            </button>
          </form>

          {radarQuery.error && (
            <div className="px-4 py-2 text-xs text-rose-300">{getErrorMessage(radarQuery.error)}</div>
          )}
          {radarQuery.data?.partial_failure && (missingSymbols.size > 0 || radarWarnings.length > 0) && (
            <div
              className="mx-4 my-2 rounded border border-amber-800 bg-amber-950/40 px-3 py-2 text-xs text-amber-100"
              role="status"
            >
              {missingSymbols.size > 0 && <div>Unavailable broker symbols: {Array.from(missingSymbols).join(', ')}</div>}
              {radarWarnings.map((warning) => (
                <div key={warning} className="mt-1 text-amber-200">{warning}</div>
              ))}
            </div>
          )}

          <ul className="divide-y divide-slate-800">
            {watchlist.map((name, index) => {
              const row = rowsByName.get(name)
              const failure = row ? undefined : failuresByName.get(name)
              const change = row?.live_price_change_pct ?? row?.price_change_pct
              const unusable = radarQuoteUnusable(row)
              const missing = missingSymbols.has(name.toUpperCase())
              const active = name === symbol
              return (
                <li key={name} className={`px-4 py-2 ${active ? 'bg-slate-800/70' : ''}`}>
                  <div className="flex items-start justify-between gap-2">
                    <button
                      type="button"
                      className="text-left min-w-0"
                      disabled={missing}
                      onClick={() => onSelectSymbol(name)}
                    >
                      <div className="text-sm text-slate-100">{name}</div>
                      {missing || failure ? (
                        <div className="text-[11px] text-amber-400">{missing ? 'symbol not found or unavailable' : failure}</div>
                      ) : (
                        <>
                          <div className="text-[11px] text-slate-500">
                            {formatPrice(radarDisplayPrice(row))}
                            {radarPriceIsOld(row) && <span className="ml-1 text-amber-400">last close</span>}
                            {row?.spread_pips != null && <span className="ml-2">spr {row.spread_pips}</span>}
                            <span className={`ml-2 ${typeof change === 'number' && change < 0 ? 'text-rose-300' : 'text-emerald-300'}`}>
                              {formatChange(change)}
                            </span>
                          </div>
                          {unusable && <div className="text-[11px] text-amber-400">quote unusable</div>}
                        </>
                      )}
                    </button>
                    <div className="flex flex-col items-end gap-1 shrink-0">
                      <button
                        type="button"
                        className="text-[11px] text-sky-300 hover:text-sky-200"
                        disabled={missing}
                        onClick={() => onComposeIdea(name)}
                      >
                        Compose
                      </button>
                      <div className="flex gap-1">
                        <button
                          type="button"
                          className="text-[11px] text-slate-500"
                          disabled={index === 0}
                          onClick={() => persist(moveWatchlistSymbol(watchlist, name, -1))}
                        >
                          Up
                        </button>
                        <button
                          type="button"
                          className="text-[11px] text-slate-500"
                          disabled={index === watchlist.length - 1}
                          onClick={() => persist(moveWatchlistSymbol(watchlist, name, 1))}
                        >
                          Down
                        </button>
                        <button
                          type="button"
                          className="text-[11px] text-slate-500"
                          onClick={() => persist(removeWatchlistSymbol(watchlist, name))}
                        >
                          Remove
                        </button>
                      </div>
                    </div>
                  </div>
                </li>
              )
            })}
          </ul>
          {watchlist.length === 0 && (
            <div className="px-4 py-6 text-xs text-slate-500">Add a broker symbol to start a list.</div>
          )}
    </WorkspacePanelShell>
  )
}
