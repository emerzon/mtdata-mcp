import { useEffect, useState } from 'react'
import { keepPreviousData, useQuery } from '@tanstack/react-query'
import { isAxiosError } from 'axios'
import { getErrorMessage, getNews, getRadar } from '../api/client'
import { every } from '../api/queryClient'
import { sessionStripQuery } from '../api/queries'
import { direction, formatMoney, formatSignedPercent, inWords } from '../lib/format'
import type { LayoutBreakpoint } from '../lib/layout'
import { newsAge, newsHighlights, radarFailure, radarQuote, radarRow, radarWarnings } from '../lib/radarDisplay'
import { loadJSON, saveJSON } from '../lib/storage'
import {
  WATCHLIST_MAX,
  WATCHLIST_STORAGE_KEY,
  addWatchlistSymbol,
  moveWatchlistSymbol,
  normalizeWatchlist,
  removeWatchlistSymbol,
  withBrokerNames,
} from '../lib/watchlist'
import type { RadarResponse } from '../types'
import { WorkspacePanelShell } from './WorkspacePanelShell'

type Props = {
  open: boolean
  onClose: () => void
  /** The symbol on the chart. */
  symbol: string
  onSelectSymbol: (symbol: string) => void
  onComposeIdea: (symbol: string) => void
  layoutBreakpoint?: LayoutBreakpoint
}

const CHANGE_COLORS = ['text-rose-300', 'text-slate-300', 'text-emerald-300']

export function RadarPanel({
  open,
  onClose,
  symbol,
  onSelectSymbol,
  onComposeIdea,
  layoutBreakpoint = 'desktop',
}: Props) {
  // Until the first answer there is no list, which is something else than an empty one.
  const [watchlist, setWatchlist] = useState<string[] | null>(() => {
    const stored = loadJSON(WATCHLIST_STORAGE_KEY)
    return stored === undefined ? null : normalizeWatchlist(stored)
  })
  const [draft, setDraft] = useState('')

  const persist = (next: string[]) => {
    setWatchlist(next)
    saveJSON(WATCHLIST_STORAGE_KEY, next)
  }

  // The order is a matter of this page. In the request it would make the server scan all symbols again.
  const names = [...(watchlist ?? [])].sort().join(',')
  const { data, error } = useQuery({
    queryKey: ['radar', names],
    queryFn: () => getRadar({ symbols: names || undefined, timeframe: 'D1', rank_by: 'watchlist', limit: WATCHLIST_MAX }),
    enabled: open && watchlist?.length !== 0,
    refetchInterval: every(20_000),
    placeholderData: keepPreviousData,
  })
  // Without a single row, the server answers with an error. It names the reason for each symbol, too.
  const refusal = isAxiosError<RadarResponse>(error) ? error.response?.data : undefined
  const reasons = refusal?.rows ? refusal : undefined
  const radar = reasons ?? data

  useEffect(() => {
    if (!data?.rows) return
    const next = watchlist
      ? withBrokerNames(watchlist, data.symbol_aliases)
      : normalizeWatchlist([symbol, ...data.rows.map((row) => row.symbol)])
    if (next.join() !== watchlist?.join()) persist(next)
  }, [data, symbol, watchlist])

  const { data: session } = useQuery({ ...sessionStripQuery(symbol), enabled: open, refetchInterval: 60_000 })
  // Each request loads pages of news websites, so ask rarely, and not again at once after a failure.
  const newsQuery = useQuery({
    queryKey: ['news', symbol],
    queryFn: () => getNews(symbol || undefined),
    enabled: open,
    staleTime: 10 * 60_000,
    refetchInterval: 10 * 60_000,
    retry: false,
  })
  const warnings = radarWarnings(radar?.warnings)

  return (
    <WorkspacePanelShell
      open={open}
      onClose={onClose}
      layoutBreakpoint={layoutBreakpoint}
      side="left"
      label="Watchlist radar"
      closeLabel="Close watchlist"
      header={
        <div>
          <h2 className="text-sm font-medium text-slate-100">Watchlist</h2>
          <p className="text-[11px] text-slate-400">Activity on your list, not opportunity.</p>
        </div>
      }
      bodyClassName="flex-1 overflow-y-auto overscroll-contain min-h-0"
    >
      <div className="px-4 py-3 border-b border-slate-800 space-y-1 text-[11px] text-slate-400">
        {session?.account && (
          <div>
            {session.account.server ?? 'Account'}
            {session.account.equity != null && (
              <span className="ml-2 text-slate-200">{formatMoney(session.account.equity, session.account.currency)}</span>
            )}
            {session.exposure_count != null && <span className="ml-2">{session.exposure_count} open positions</span>}
          </div>
        )}
        {session?.market_status?.status && (
          <div>
            {symbol}: {inWords(session.market_status.status)}
          </div>
        )}
        {session?.failed_sections?.account && (
          <div title={session.failed_sections.account}>Account unavailable</div>
        )}
        {newsQuery.error && <div title={getErrorMessage(newsQuery.error)}>News unavailable</div>}
        {newsHighlights(newsQuery.data?.items ?? []).map((item) => (
          <div key={item.title} className="truncate" title={item.title}>
            {newsAge(item) && <span className="mr-2 text-slate-300">{newsAge(item)}</span>}
            {item.title}
          </div>
        ))}
      </div>

      <form
        className="flex gap-2 px-4 py-3 border-b border-slate-800"
        onSubmit={(event) => {
          event.preventDefault()
          if (!draft.trim()) return
          persist(addWatchlistSymbol(watchlist ?? [], draft))
          setDraft('')
        }}
      >
        <input
          className="flex-1 bg-slate-800 text-slate-200 text-xs rounded px-2 py-1.5 border border-slate-700"
          value={draft}
          placeholder="Add symbol"
          aria-label="Add symbol"
          onChange={(event) => setDraft(event.target.value)}
        />
        <button type="submit" className="text-xs px-2 py-1 rounded border border-slate-700 text-slate-300">
          Add
        </button>
      </form>

      {error && !reasons && <div className="px-4 py-2 text-xs text-rose-300">{getErrorMessage(error)}</div>}
      {warnings.length > 0 && (
        <div
          className="mx-4 my-2 rounded border border-amber-800 bg-amber-950/40 px-3 py-2 text-xs text-amber-100"
          role="status"
        >
          {warnings.map((warning) => <div key={warning}>{warning}</div>)}
        </div>
      )}

      <ul className="divide-y divide-slate-800">
        {(watchlist ?? []).map((name, index, list) => (
          <li key={name} className={`flex items-start justify-between gap-2 px-4 py-2 ${name === symbol ? 'bg-slate-800/70' : ''}`}>
            <button type="button" className="min-w-0 text-left" onClick={() => onSelectSymbol(name)}>
              <div className="text-sm text-slate-100">{name}</div>
              <WatchlistQuote name={name} radar={radar} />
            </button>
            <div className="flex shrink-0 flex-col items-end gap-1 text-[11px] text-slate-400">
              <button
                type="button"
                className="text-sky-300 hover:text-sky-200"
                aria-label={`Compose an idea for ${name}`}
                onClick={() => onComposeIdea(name)}
              >
                Compose
              </button>
              <div className="flex gap-1">
                <button
                  type="button"
                  aria-label={`Move ${name} up`}
                  disabled={index === 0}
                  onClick={() => persist(moveWatchlistSymbol(list, name, -1))}
                >
                  Up
                </button>
                <button
                  type="button"
                  aria-label={`Move ${name} down`}
                  disabled={index === list.length - 1}
                  onClick={() => persist(moveWatchlistSymbol(list, name, 1))}
                >
                  Down
                </button>
                <button
                  type="button"
                  aria-label={`Remove ${name}`}
                  onClick={() => persist(removeWatchlistSymbol(list, name))}
                >
                  Remove
                </button>
              </div>
            </div>
          </li>
        ))}
      </ul>
      {watchlist?.length === 0 && (
        <div className="px-4 py-6 text-xs text-slate-400">Add a broker symbol to start a list.</div>
      )}
    </WorkspacePanelShell>
  )
}

function WatchlistQuote({ name, radar }: { name: string; radar?: RadarResponse }) {
  const row = radarRow(radar, name)
  const failure = radarFailure(radar, name)
  if (!row) return <div className={`text-[11px] ${failure ? 'text-amber-400' : 'text-slate-400'}`}>{failure ?? '—'}</div>
  const { price, note, change, period, spread } = radarQuote(row, radar)
  return (
    <div className="flex flex-wrap gap-x-2 text-[11px] text-slate-400">
      <span className="text-slate-200">{price ?? '—'}</span>
      {note && <span className="text-amber-400">{note}</span>}
      <span>
        <span className={CHANGE_COLORS[direction(change) + 1]}>{formatSignedPercent(change)}</span> {period}
      </span>
      {spread && <span>spread {spread}</span>}
    </div>
  )
}
