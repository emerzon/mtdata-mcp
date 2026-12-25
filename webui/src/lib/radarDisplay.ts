import type { NewsRow, RadarResponse, RadarRow } from '../types'
import { normalizeSymbol } from './watchlist'

export function radarDisplayPrice(
  row?: Pick<RadarRow, 'mid' | 'last' | 'bar_close'> | null,
): number | undefined {
  return row?.mid ?? row?.last ?? row?.bar_close
}

/** Without a quote, the price is the close of the last complete bar, which can be hours or days old. */
export function radarPriceIsOld(row?: Pick<RadarRow, 'mid' | 'last' | 'bar_close'> | null): boolean {
  return row?.bar_close != null && row.mid == null && row.last == null
}

/** The watchlist has capital letters only, but the server answers in the spelling of the broker, such as SpotCrude. */
function byWatchlistName<T>(entries: [string, T][], aliases: Record<string, string> = {}): Map<string, T> {
  const found = new Map(entries.map(([name, value]) => [normalizeSymbol(name), value]))
  for (const [asked, name] of Object.entries(aliases)) {
    const value = found.get(normalizeSymbol(name))
    if (value !== undefined) found.set(normalizeSymbol(asked), value)
  }
  return found
}

export function radarRowsByName(radar?: RadarResponse): Map<string, RadarRow> {
  return byWatchlistName((radar?.rows ?? []).map((row) => [row.symbol, row]), radar?.symbol_aliases)
}

/** Why symbols that the broker has are without a row. */
export function radarFailuresByName(radar?: RadarResponse): Map<string, string> {
  return byWatchlistName([
    ...(radar?.unavailable_symbols ?? []).map((name): [string, string] => [name, 'no data']),
    ...(radar?.failed_symbols ?? []).flatMap(({ reason, symbols }) => symbols.map((name): [string, string] => [name, reason])),
  ], radar?.symbol_aliases)
}

export function radarQuoteUnusable(
  row?: Pick<RadarRow, 'quote_not_live_ready' | 'quote_usable_for_live_trading'> | null,
): boolean {
  return (
    row?.quote_not_live_ready === true
    || row?.quote_usable_for_live_trading === false
  )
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

export function radarMissingSymbolSet(symbols: string[] | null | undefined): Set<string> {
  return new Set(
    (symbols ?? [])
      .map(normalizeSymbol)
      .filter(Boolean)
  )
}
