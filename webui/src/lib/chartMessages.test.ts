import { describe, expect, it } from 'vitest'
import { answers } from '../test/answers'
import { barNotes, chartWarnings, closedSince } from './chartMessages'

const { history, history_live, history_indicators, history_looking_ahead, history_closed, tick, tick_closed, volume_profile } = answers

describe('warnings of a chart', () => {
  it('are none in an open market, also with indicators on the forming bar', () => {
    expect(history_indicators.warnings).toHaveLength(2)
    expect(chartWarnings({ window: history, live: history_live, others: [tick, volume_profile] })).toEqual([])
    expect(chartWarnings({ window: history, live: history_indicators, others: [tick] })).toEqual([])
  })

  it('are none in a closed market, which is one note', () => {
    expect(chartWarnings({ window: history_closed, live: history_closed, others: [tick_closed] })).toEqual([])
    expect(closedSince(tick_closed, history_closed)).toBe(Date.parse('2026-12-18T21:59:59Z') / 1000)
    expect(closedSince(undefined, history_closed)).toBe(Date.parse('2026-12-18T22:00:00Z') / 1000)
    expect(closedSince(tick, history)).toBeUndefined()
  })

  it('name a filter that looks ahead once, although both answers do', () => {
    expect(chartWarnings({ window: history_looking_ahead, live: history_looking_ahead }))
      .toEqual(['Zero-phase denoise uses future observations and is not usable for live trading.'])
  })

  it('leave it to the latest answer to say that bars are old', () => {
    const old = { warnings: [{ code: 'data_stale', message: 'There is no bar since yesterday.' }] }
    expect(chartWarnings({ window: old })).toEqual(['There is no bar since yesterday.'])
    expect(chartWarnings({ window: old, live: history_live })).toEqual([])
    expect(chartWarnings({ window: old, live: old })).toEqual(['There is no bar since yesterday.'])
  })

  it('keep holidays and holes as a note', () => {
    const holes = { warnings: [{ code: 'missing_bars', message: '5 bars are missing.' }] }
    expect(chartWarnings({ window: holes })).toEqual([])
    expect(barNotes(holes)).toBe('5 bars are missing.')
    expect(barNotes(history)).toBe('')
  })
})
