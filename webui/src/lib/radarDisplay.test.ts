import { describe, expect, it } from 'vitest'
import { answers } from '../test/answers'
import type { NewsRow, RadarRow } from '../types'
import { newsAge, newsHighlights, radarFailure, radarQuote, radarRow, radarWarnings } from './radarDisplay'

describe('a row of the watchlist', () => {
  const [open] = answers.radar.rows!
  const [closed] = answers.radar_closed.rows!
  const [quiet] = answers.radar_quiet.rows!

  it('shows the present price and the change since the close of yesterday', () => {
    const row = { ...open, mid: 1.1033, live_price_change_pct: 0.3, price_change_pct: -0.31 }
    expect(radarQuote(row, answers.radar))
      .toEqual({ price: '1.1033', note: undefined, change: 0.3, period: 'today', spread: '1 pips' })
  })

  it('shows the last close and the change of that day while the market is closed', () => {
    const row = { ...closed, price_change_pct: -0.55 }
    expect(radarQuote(row, answers.radar_closed))
      .toMatchObject({ price: closed.bar_close!.toFixed(4), note: 'last close', change: -0.55, period: 'last day' })
  })

  it('stays with the last quote and with today while nobody trades in an open market', () => {
    const row = { ...quiet, mid: 1.1033, live_price_change_pct: 0.3 }
    const shown = { price: '1.1033', note: 'old quote', change: 0.3, period: 'today' }
    expect(radarQuote(row, answers.radar_quiet)).toMatchObject(shown)
    // After one minute, the reason is another one.
    expect(radarQuote({ ...row, quote_freshness_reason: 'quote_age_exceeds_live_threshold' })).toMatchObject(shown)
  })

  it('says why nobody can trade at a price in an open market', () => {
    const row: RadarRow = { symbol: 'USDSEK', bar_close: 9.2, mid: 9.3, quote_usable_for_live_trading: false }
    expect(radarQuote(row, { quote_freshness_reason: 'no_broker_connection' }))
      .toMatchObject({ price: '9.3', note: 'no broker connection', period: 'today' })
    expect(radarQuote(row).note).toBe('no usable quote')
  })

  it('gives the spread in percent if the symbol has no pips', () => {
    expect(radarQuote({ symbol: 'US500', spread_pct: 0.000273 }).spread).toBe('0.00027%')
    expect(radarQuote({ symbol: 'US500' }).spread).toBeUndefined()
  })
})

describe('names of the watchlist and of the broker', () => {
  it('finds the row of a symbol that the broker writes in another way', () => {
    expect(radarRow(answers.radar, 'eurusd')?.symbol).toBe('EURUSD')
    expect(radarRow(answers.radar, 'EURUSD')?.symbol).toBe('EURUSD')
    expect(radarRow(answers.radar, 'NOSUCH')).toBeUndefined()
    expect(radarRow(undefined, 'EURUSD')).toBeUndefined()
  })

  it('says why a symbol has no row', () => {
    const radar = {
      symbol_aliases: { 'TSLA-NAS': 'Tsla.nas' },
      unavailable_symbols: ['TSLA-NAS', 'BTCUSD'],
      failed_symbols: [{ reason: 'too few bars', count: 1, symbols: ['Tsla.nas'] }],
    }
    expect(radarFailure(radar, 'TSLA-NAS')).toBe('too few bars')
    expect(radarFailure(radar, 'BTCUSD')).toBe('no data')
    expect(radarFailure(answers.radar, 'NOSUCH')).toBe('The broker does not have this symbol.')
    expect(radarFailure(answers.radar, 'EURUSD')).toBeUndefined()
  })
})

describe('messages above the watchlist', () => {
  it('leave out what the rows say, and keep all others', () => {
    const split = { code: 'possible_stock_split', message: 'TSLA may have been split.' }
    expect(radarWarnings(answers.radar.warnings)).toEqual([])
    expect(radarWarnings(answers.radar_closed.warnings)).toEqual([])
    expect(radarWarnings(answers.radar_quiet.warnings)).toEqual([])
    expect(radarWarnings([...answers.radar.warnings!, split, 'Something else.'])).toEqual([split.message, 'Something else.'])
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
