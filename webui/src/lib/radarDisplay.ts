import type { NewsRow, OutputWarningLike, RadarResponse, RadarRow } from '../types'
import { outputWarningMessage } from './compactForecast'
import { priceDecimals } from './decimals'
import { inWords } from './format'

/** The broker writes some names in another way than the user, and answers with its own. */
export function radarRow(radar: RadarResponse | undefined, name: string): RadarRow | undefined {
  const symbol = radar?.symbol_aliases?.[name] ?? name
  return radar?.rows?.find((row) => row.symbol === symbol)
}

/** Why a symbol has no row. */
export function radarFailure(radar: RadarResponse | undefined, name: string): string | undefined {
  if (radar?.missing_symbols?.includes(name)) return 'The broker does not have this symbol.'
  const symbol = radar?.symbol_aliases?.[name] ?? name
  const group = radar?.failed_symbols?.find(({ symbols }) => symbols.includes(symbol))
  return group?.reason ?? (radar?.unavailable_symbols?.includes(name) ? 'no data' : undefined)
}

export type RadarQuote = {
  price?: string
  /** What is special about the price: the market is closed, or nobody can trade at it. */
  note?: string
  change?: number
  /** What the change covers. */
  period: 'today' | 'last day'
  spread?: string
}

/** Reasons that only say how old a quote is. */
const OLD = ['quote_age_exceeds_live_threshold', 'stale_age']

/** The price now and its change since the close of yesterday, or in a closed market those of the last trading day. */
export function radarQuote(row: RadarRow, radar?: RadarResponse): RadarQuote {
  const reason = row.quote_freshness_reason ?? radar?.quote_freshness_reason ?? 'no usable quote'
  const isClosed = reason === 'market_closed'
  const price = isClosed ? row.bar_close ?? row.mid : row.mid ?? row.last ?? row.bar_close
  const decimals = priceDecimals(undefined, [row.bid, row.ask, row.bar_close].filter((value) => value !== undefined))
  const spread = row.spread_pips != null
    ? `${row.spread_pips} pips`
    : row.spread_pct != null ? `${Number(row.spread_pct.toPrecision(2))}%` : undefined
  return {
    price: price?.toFixed(decimals),
    note: isClosed
      ? 'last close'
      : row.quote_usable_for_live_trading ? undefined : OLD.includes(reason) ? 'old quote' : inWords(reason),
    change: isClosed ? row.price_change_pct : row.live_price_change_pct,
    period: isClosed ? 'last day' : 'today',
    spread,
  }
}

/** What the rows say themselves needs no message of its own. */
const SAID_IN_ROWS = ['symbols_not_found', 'market_closed', 'data_stale']

export function radarWarnings(warnings: OutputWarningLike[] = []): string[] {
  return warnings
    .filter((warning) => typeof warning === 'string' || !SAID_IN_ROWS.includes(warning.code ?? ''))
    .map(outputWarningMessage)
}

/** The two headlines at the top and the next release, which can stand far below them. */
export function newsHighlights(rows: NewsRow[]): NewsRow[] {
  const release = rows.find((row) => row.bucket === 'upcoming_events')
  const headlines = rows.filter((row) => row.bucket !== 'upcoming_events')
  return release ? [...headlines.slice(0, 2), release] : headlines.slice(0, 3)
}

const relativeTime = new Intl.RelativeTimeFormat('en')

/** How far away a row is by now. The answer of the server stays on the page for minutes, and its own words grow old. */
export function newsAge(row: NewsRow, now = Date.now()): string | undefined {
  const at = row.scheduled_at ?? row.published_at
  if (!at?.includes('T')) return row.relative_time // only the day is known
  const minutes = Math.round((Date.parse(at) - now) / 60_000)
  if (Math.abs(minutes) < 60) return relativeTime.format(minutes, 'minute')
  if (Math.abs(minutes) < 24 * 60) return relativeTime.format(Math.trunc(minutes / 60), 'hour')
  return relativeTime.format(Math.trunc(minutes / (24 * 60)), 'day')
}
