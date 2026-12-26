import { describe, expect, it } from 'vitest'
import { answers } from '../test/answers'
import { barNotes, chartWarnings, pauseNote } from './chartMessages'

const {
  history, history_live, history_indicators, history_looking_ahead, history_closed, history_quiet, tick, tick_closed,
  tick_quiet, volume_profile,
} = answers
const iso = (epochSeconds: number) => new Date(epochSeconds * 1000).toISOString()

describe('warnings of a chart', () => {
  it('are none in an open market, also with indicators on the forming bar', () => {
    expect(history_indicators.warnings).toHaveLength(2)
    expect(chartWarnings({ window: history, live: history_live, quote: tick, others: [volume_profile] })).toEqual([])
    expect(chartWarnings({ window: history, live: history_indicators, quote: tick })).toEqual([])
    expect(pauseNote({ window: history, live: history_live, quote: tick }, iso)).toBeUndefined()
  })

  it('are none if the history is so short that an average starts within the window, as on any monthly chart', () => {
    const start = { code: 'indicator_values_missing', message: 'Of 240 candles, some have no value: ema_20 on 19.' }
    expect(chartWarnings({ window: { warnings: [start] }, live: history_indicators, quote: tick })).toEqual([])
  })

  it('are none in a closed market, which is one note', () => {
    const closed = { window: history_closed, live: history_closed, quote: tick_closed }
    expect(chartWarnings(closed)).toEqual([])
    expect(pauseNote(closed, iso)).toBe('Market closed since 2026-12-18T21:59:59.000Z.')
    expect(pauseNote({ window: history_closed }, iso)).toBe('Market closed since 2026-12-18T22:00:00.000Z.')
  })

  it('are none while nobody trades, which is a note that does not count the seconds', () => {
    const quiet = { window: history_quiet, live: history_quiet, quote: tick_quiet }
    expect(chartWarnings(quiet)).toEqual([])
    expect(pauseNote(quiet, iso)).toBe('No new quote since 2026-12-22T13:50:00.000Z.')
    // A minute without a quote is nothing special.
    const [stale] = tick_quiet.warnings!
    const quote = { warnings: [{ ...(stale as object), code: 'data_delayed', message: 'Tick for EURUSD is stale (73.1s old).' }] }
    expect(chartWarnings({ window: history, live: history_live, quote })).toEqual([])
    expect(pauseNote({ window: history, live: history_live, quote }, iso)).toBeUndefined()
  })

  it('name a filter that looks ahead once, although both answers do', () => {
    expect(chartWarnings({ window: history_looking_ahead, live: history_looking_ahead }))
      .toEqual(['Zero-phase denoise uses future observations and is not usable for live trading.'])
  })

  it('leave it to the latest answer to say that bars are old', () => {
    const old = { warnings: [{ code: 'data_stale', message: 'There is no bar since yesterday.' }] }
    expect(chartWarnings({ window: old })).toEqual(['There is no bar since yesterday.'])
    expect(chartWarnings({ window: old, live: history_live })).toEqual([])
    expect(chartWarnings({ window: old, live: old, quote: tick })).toEqual(['There is no bar since yesterday.'])
  })

  it('keep holidays and holes as a note', () => {
    const holes = { warnings: [{ code: 'missing_bars', message: '5 bars are missing.' }] }
    expect(chartWarnings({ window: holes })).toEqual([])
    expect(barNotes(holes)).toBe('5 bars are missing.')
    expect(barNotes(history)).toBe('')
  })
})
