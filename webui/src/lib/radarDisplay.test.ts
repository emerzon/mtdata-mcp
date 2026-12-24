import { describe, expect, it } from 'vitest'
import type { NewsRow } from '../types'
import {
  newsAge,
  newsHighlights,
  radarDisplayPrice,
  radarMissingSymbolSet,
  radarQuoteUnusable,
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
