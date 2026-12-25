import { describe, expect, it } from 'vitest'
import type { NewsRow } from '../types'
import {
  newsAge,
  newsHighlights,
  radarDisplayPrice,
  radarFailuresByName,
  radarMissingSymbolSet,
  radarPriceIsOld,
  radarQuoteUnusable,
  radarRowsByName,
} from './radarDisplay'

describe('radarDisplayPrice', () => {
  it('falls back to bar_close when mid and last are absent', () => {
    expect(radarDisplayPrice({ bar_close: 1.08 })).toBe(1.08)
  })

  it('prefers mid, then last, then bar_close', () => {
    expect(radarDisplayPrice({ mid: 1.1, last: 1.09, bar_close: 1.08 })).toBe(1.1)
    expect(radarDisplayPrice({ last: 1.09, bar_close: 1.08 })).toBe(1.09)
  })
})

describe('radarPriceIsOld', () => {
  it('marks a price that is only the close of the last complete bar', () => {
    expect(radarPriceIsOld({ bar_close: 1.08 })).toBe(true)
    expect(radarPriceIsOld({ mid: 1.1, bar_close: 1.08 })).toBe(false)
    expect(radarPriceIsOld({ last: 1.1, bar_close: 1.08 })).toBe(false)
    expect(radarPriceIsOld({})).toBe(false)
    expect(radarPriceIsOld(undefined)).toBe(false)
  })
})

describe('names of the watchlist and of the broker', () => {
  const radar = {
    rows: [{ symbol: 'SpotCrude', mid: 70 }, { symbol: 'EURUSD', mid: 1.1 }],
    symbol_aliases: { SPOTCRUDE: 'SpotCrude', 'EUR/USD': 'EURUSD', 'TSLA-NAS': 'Tsla.nas' },
    unavailable_symbols: ['TSLA-NAS', 'BTCUSD'],
    failed_symbols: [{ reason: 'too few bars', count: 1, symbols: ['Tsla.nas'] }],
  }

  it('finds the row of a symbol in every spelling', () => {
    const rows = radarRowsByName(radar)
    expect(rows.get('SPOTCRUDE')?.mid).toBe(70)
    expect(rows.get('EUR/USD')?.mid).toBe(1.1)
    expect(rows.get('EURUSD')?.mid).toBe(1.1)
    expect(rows.get('BTCUSD')).toBeUndefined()
    expect(radarRowsByName(undefined).size).toBe(0)
  })

  it('says why a symbol has no row', () => {
    const failures = radarFailuresByName(radar)
    expect(failures.get('TSLA-NAS')).toBe('too few bars')
    expect(failures.get('BTCUSD')).toBe('no data')
    expect(failures.get('EURUSD')).toBeUndefined()
    expect(radarFailuresByName(undefined).size).toBe(0)
  })
})

describe('radarQuoteUnusable', () => {
  it('treats quote_not_live_ready as unusable', () => {
    expect(radarQuoteUnusable({ quote_not_live_ready: true })).toBe(true)
  })
})

describe('news above the watchlist', () => {
  const row = (title: string, bucket = 'related_news', more: Partial<NewsRow> = {}): NewsRow => ({ title, bucket, ...more })

  it('shows the next release below two headlines, however many headlines there are', () => {
    const headlines = ['a', 'b', 'c', 'd'].map((title) => row(title))
    const releases = [row('payrolls', 'upcoming_events'), row('CPI', 'upcoming_events')]
    const titles = (rows: NewsRow[]) => newsHighlights(rows).map((item) => item.title)
    expect(titles([...headlines, ...releases])).toEqual(['a', 'b', 'payrolls'])
    expect(titles([...releases, ...headlines])).toEqual(['a', 'b', 'payrolls'])
    expect(titles(headlines)).toEqual(['a', 'b', 'c'])
    expect(titles([])).toEqual([])
  })

  it('counts the time from now and not from the moment of the request', () => {
    const now = Date.parse('2026-12-24T15:55:00Z')
    const words = 'in 30 minutes'
    expect(newsAge(row('payrolls', 'upcoming_events', { scheduled_at: '2026-12-24T16:00:00Z', relative_time: words }), now)).toBe('in 5 minutes')
    expect(newsAge(row('a', 'related_news', { published_at: '2026-12-24T13:20:00Z' }), now)).toBe('2 hours ago')
    expect(newsAge(row('b', 'related_news', { published_at: '2026-12-21T13:20:00Z' }), now)).toBe('3 days ago')
  })

  it('keeps the words of the server if only the day is known', () => {
    expect(newsAge(row('CPI', 'upcoming_events', { scheduled_at: '2026-12-28', relative_time: 'in 4 days' }))).toBe('in 4 days')
    expect(newsAge(row('a', 'general_news', { relative_time: 'today' }))).toBe('today')
    expect(newsAge(row('a'))).toBeUndefined()
  })
})

describe('radarMissingSymbolSet', () => {
  it('normalizes authoritative missing broker names', () => {
    expect(radarMissingSymbolSet([' nope ', 'eur/usd'])).toEqual(new Set(['NOPE', 'EUR/USD']))
  })

  it('ignores blank symbols and coalesces differently cased duplicates', () => {
    expect(radarMissingSymbolSet([' eurusd ', 'EURUSD', ' '])).toEqual(new Set(['EURUSD']))
    expect(radarMissingSymbolSet(undefined)).toEqual(new Set())
    expect(radarMissingSymbolSet(null)).toEqual(new Set())
  })
})
