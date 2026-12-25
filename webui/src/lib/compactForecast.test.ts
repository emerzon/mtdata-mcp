import { describe, expect, it } from 'vitest'
import {
  backtestResultFeedback,
  backtestVerdict,
  chartPriceFromCompactRow,
  directionEvidence,
  forecastCheck,
  forecastCurves,
  forecastResultFeedback,
  mapCompactForecastToSeries,
  rowIntervalBounds,
} from './compactForecast'
import { answers } from '../test/answers'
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

describe('curves of a forecast', () => {
  it('are its path and its range', () => {
    const curves = forecastCurves(answers.forecast)
    expect(curves.map((curve) => curve.name)).toEqual(['forecast', 'lower', 'upper'])
    const [first] = answers.forecast.forecast!
    expect(curves.map((curve) => curve.points[0])).toEqual([first.value, first.lower_price, first.upper_price].map(
      (value) => ({ time: Date.parse(first.time!) / 1000, value })
    ))
    expect(curves[0].points).toHaveLength(12)
  })

  it('are none without prices', () => {
    expect(forecastCurves(undefined)).toEqual([])
    expect(forecastCurves({ forecast: [] })).toEqual([])
    expect(forecastCurves({ forecast: [{ time: '2024-01-01T00:00:00Z', return: 0.01 }] })).toEqual([])
  })
})

describe('a forecast from the past against what came', () => {
  const time = (index: number) => Date.parse(answers.forecast.forecast![index].time!) / 1000
  const bar = (index: number, close: number) => ({ time: time(index), open: close, high: close, low: close, close })

  it('counts finished bars, and compares the error with the price at the start', () => {
    const forecast = { ...answers.forecast, last_price: 1.1 }
    const values = forecast.forecast!.map((row) => row.value!)
    const text = forecastCheck(forecast, [bar(0, values[0] + 0.001), bar(1, values[1] + 0.0004)])
    expect(text).toBe(
      `After 2 of 12 bars: forecast ${values[1].toFixed(5)}, price ${(values[1] + 0.0004).toFixed(5)}, inside the range.` +
      ' Mean error 0.0007, and 0.00071 if the price had stayed the same.'
    )
  })

  it('judges the direction only if the forecast had one', () => {
    const forecast = {
      last_price: 100, digits: 1, forecast_vs_last_price: { direction: 'bullish', direction_actionable: true },
      forecast: [{ time: answers.forecast.forecast![0].time, value: 110, lower: 105, upper: 115 }],
    }
    expect(forecastCheck(forecast, [bar(0, 90)])).toContain('price 90.0, outside the range. Direction wrong.')
    expect(forecastCheck(forecast, [bar(0, 112)])).toContain('Direction right.')
    expect(forecastCheck({ ...forecast, forecast_vs_last_price: undefined }, [bar(0, 112)])).not.toContain('Direction')
  })

  it('says nothing before a bar has finished', () => expect(forecastCheck(answers.forecast, [])).toBeNull())
})

describe('forecastResultFeedback', () => {
  it('sums up an ordinary forecast without a warning tone', () => {
    const feedback = forecastResultFeedback(answers.forecast)
    expect(feedback.tone).toBe('success')
    expect(feedback.summary).toMatch(/^1\.\d{5} at the end \([+-]?0\.\d\d%\) · No clear direction · 90% range 1\.\d{5} to 1\.\d{5}$/)
    expect(feedback.details).toEqual([])
  })

  it('names a direction only if the range confirms it', () => {
    const context = { direction: 'bullish', direction_actionable: true, horizon_delta_pct: 0.4 }
    const result = { ci_alpha: 0.025, digits: 1, forecast: [{ time: 't', value: 104, lower: 101, upper: 107 }] }
    expect(forecastResultFeedback({ ...result, forecast_vs_last_price: context }).summary)
      .toBe('104.0 at the end (+0.40%) · Direction: bullish · 97.5% range 101.0 to 107.0')
  })

  it('shows warnings and reasons for caution', () => {
    const feedback = forecastResultFeedback({
      ci_alpha: 0.1,
      trust_blockers: ['forecast_uncertainty_not_available'],
      warnings: ['Low-history forecast.', { code: 'history_too_short', message: 'Low-history forecast.' }],
    })
    expect(feedback).toEqual({
      tone: 'warning',
      summary: 'No clear direction · No range',
      details: ['Low-history forecast.', 'Caution: forecast uncertainty not available'],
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
        warnings: ['ses missed 2 of 50 test points.', { message: 'Gaps in the history.' }],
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
})
