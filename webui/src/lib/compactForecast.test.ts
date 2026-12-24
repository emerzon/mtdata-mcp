import { describe, expect, it } from 'vitest'
import {
  backtestResultFeedback,
  backtestVerdict,
  chartPriceFromCompactRow,
  computeAnchorForecastMetrics,
  directionEvidence,
  forecastResultFeedback,
  formatSignedPercent,
  mapCompactForecastToSeries,
  rowIntervalBounds,
} from './compactForecast'
import type { BacktestMethodRow, BacktestResult } from '../types'

describe('chartPriceFromCompactRow', () => {
  it('prefers price over value', () => {
    expect(chartPriceFromCompactRow({ time: 't', price: 101, value: 1 })).toBe(101)
  })

  it('falls back to value', () => {
    expect(chartPriceFromCompactRow({ time: 't', value: 1.2 })).toBe(1.2)
  })

  it('rejects non-finite prices', () => {
    expect(chartPriceFromCompactRow({ time: 't', value: Number.NaN })).toBeUndefined()
    expect(chartPriceFromCompactRow({ time: 't' })).toBeUndefined()
  })
})

describe('rowIntervalBounds', () => {
  it('reads price bounds from the row', () => {
    expect(
      rowIntervalBounds({ time: 't', value: 100, lower_price: 99, upper_price: 101 })
    ).toEqual({ lower: 99, upper: 101 })
  })

  it('reads generic lower/upper bounds', () => {
    expect(rowIntervalBounds({ time: 't', value: 100, lower: 98, upper: 102 })).toEqual({
      lower: 98,
      upper: 102,
    })
  })
})

describe('mapCompactForecastToSeries', () => {
  it('builds chart points from time + price/value', () => {
    const series = mapCompactForecastToSeries([
      { time: '2024-01-01T00:00:00Z', value: 1.1 },
      { time: '2024-01-01T01:00:00Z', price: 1.2 },
    ])
    expect(series.values).toEqual([1.1, 1.2])
    expect(series.times).toHaveLength(2)
    expect(series.lower).toBeUndefined()
    expect(series.upper).toBeUndefined()
  })

  it('attaches interval bounds from the row', () => {
    const series = mapCompactForecastToSeries([
      { time: '2024-01-01T00:00:00Z', value: 100, lower_price: 99, upper_price: 101 },
      { time: '2024-01-01T01:00:00Z', value: 101, lower_price: 99.5, upper_price: 102.5 },
    ])
    expect(series.lower).toEqual([99, 99.5])
    expect(series.upper).toEqual([101, 102.5])
  })

  it('throws when a compact row has no finite chart price', () => {
    expect(() =>
      mapCompactForecastToSeries([{ time: '2024-01-01T00:00:00Z', return: 0.01 }])
    ).toThrow(/no finite chart price/)
  })

  it('does not synthesize times or read parallel arrays', () => {
    const series = mapCompactForecastToSeries([{ time: '2024-01-01T00:00:00Z', value: 1 }])
    expect(series.times[0]).toBeGreaterThan(0)
    expect(series.values).toEqual([1])
  })
})

describe('computeAnchorForecastMetrics', () => {
  it('scores terminal direction from the anchor without future actual baselines', () => {
    const metrics = computeAnchorForecastMetrics([110, 109], [90, 95], 100)
    expect(metrics?.overlap).toBe(2)
    expect(metrics?.dirAcc).toBe(0)
  })

  it('matches a correct terminal call even when intermediate path directions differ', () => {
    const metrics = computeAnchorForecastMetrics([90, 110], [110, 105], 100)
    expect(metrics?.dirAcc).toBe(100)
  })

  it('marks a flat terminal forecast as no directional call', () => {
    expect(computeAnchorForecastMetrics([100], [101], 100)?.dirAcc).toBeNull()
  })
})

describe('forecastResultFeedback', () => {
  it('sums up an ordinary forecast without a warning tone', () => {
    expect(
      forecastResultFeedback({
        ci_status: 'available',
        ci_alpha: 0.1,
        forecast_vs_last_price: { direction: 'neutral', direction_actionable: false, horizon_delta_pct: -0.0109 },
      })
    ).toEqual({ tone: 'success', summary: '-0.01% at the end · No clear direction · 90% range', details: [] })
  })

  it('names a direction only if the range confirms it', () => {
    const context = { direction: 'bullish', direction_actionable: true, horizon_delta_pct: 0.4 }
    expect(
      forecastResultFeedback({ ci_status: 'available', ci_alpha: 0.025, forecast_vs_last_price: context }).summary
    ).toBe('+0.40% at the end · Direction: bullish · 97.5% range')
  })

  it('shows warnings and reasons for caution', () => {
    const feedback = forecastResultFeedback({
      ci_status: 'unavailable',
      ci_alpha: 0.1,
      trust_blockers: ['insufficient_history_sample'],
      warnings: ['Low-history forecast.', { code: 'data_warning', message: 'Low-history forecast.' }],
    })
    expect(feedback).toEqual({
      tone: 'warning',
      summary: 'No clear direction · No range',
      details: ['Low-history forecast.', 'Caution: insufficient history sample'],
    })
  })
})

const row = (values: Partial<BacktestMethodRow> = {}): BacktestMethodRow => ({
  rank: 1,
  method: 'theta',
  status: 'complete',
  successful_tests: 50,
  ...values,
})

const backtest = (values: Partial<BacktestResult> = {}): BacktestResult => ({
  symbol: 'EURUSD',
  timeframe: 'H1',
  status: 'complete',
  recommendation: { method: 'theta', beats_benchmark: true, explanation: 'theta was better.' },
  ...values,
})

describe('backtestResultFeedback', () => {
  it('leads with the recommendation', () => {
    expect(backtestResultFeedback(backtest())).toEqual({
      tone: 'success',
      summary: 'theta was better.',
      details: [],
    })
  })

  it('warns when no method beats the simplest forecast', () => {
    const feedback = backtestResultFeedback(
      backtest({
        recommendation: { method: 'naive', beats_benchmark: false, explanation: 'No method was better.' },
      })
    )
    expect(feedback.tone).toBe('warning')
    expect(feedback.summary).toBe('No method was better.')
  })

  it('warns about methods that missed test points', () => {
    const feedback = backtestResultFeedback(
      backtest({
        status: 'partial',
        warnings: ['ses missed 2 of 50 test points.', { code: 'data_warning', message: 'Gaps in the history.' }],
      })
    )
    expect(feedback.tone).toBe('warning')
    expect(feedback.details).toEqual(['ses missed 2 of 50 test points.', 'Gaps in the history.'])
  })

  it('does not call a failed backtest a success', () => {
    const feedback = backtestResultFeedback(backtest({ status: 'failed', recommendation: undefined }))
    expect(feedback).toEqual({ tone: 'error', summary: 'Backtest: failed', details: [] })
  })
})

describe('backtest table', () => {
  it('writes verdicts in plain words', () => {
    expect(backtestVerdict(row({ verdict: 'no_clear_difference' }))).toBe('no clear difference')
    expect(backtestVerdict(row())).toBeNull()
  })

  it('colours the direction only if chance does not explain it', () => {
    const accuracy = (low: number, high: number) =>
      directionEvidence(row({ directional_accuracy_low_95: low, directional_accuracy_high_95: high }))
    expect(accuracy(0.4, 0.67)).toBe('unclear')
    expect(accuracy(0.55, 0.8)).toBe('good')
    expect(accuracy(0.2, 0.45)).toBe('bad')
    expect(directionEvidence(row())).toBe('unclear')
  })

  it('shows signs, so that worse and better cannot be mixed up', () => {
    expect(formatSignedPercent(3.47, 1)).toBe('+3.5%')
    expect(formatSignedPercent(-0.0405, 3)).toBe('-0.041%')
    expect(formatSignedPercent(0, 1)).toBe('0.0%')
    expect(formatSignedPercent(null, 1)).toBe('-')
    expect(formatSignedPercent(undefined, 1)).toBe('-')
  })
})
