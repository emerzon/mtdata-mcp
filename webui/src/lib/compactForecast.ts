/**
 * Compact dedicated-panel forecast / backtest adapters.
 * Focused screens always receive the backend compact payload.
 */

import { formatSignedPercent, inWords } from './format'
import { toUtcSec } from './time'
import type {
  BacktestMethodRow,
  BacktestResult,
  ChartOverlay,
  CompactForecastRow,
  ForecastPayload,
  HistoryBar,
  OutputWarningLike,
} from '../types'

export type CompactForecastSeries = {
  times: number[]
  values: number[]
  lower?: number[]
  upper?: number[]
}

export function chartPriceFromCompactRow(row: CompactForecastRow): number | undefined {
  const price = row.price ?? row.value
  return typeof price === 'number' && Number.isFinite(price) ? price : undefined
}

export function rowIntervalBounds(row: CompactForecastRow): { lower: number; upper: number } | undefined {
  const lower = row.lower_price ?? row.lower
  const upper = row.upper_price ?? row.upper
  if (
    typeof lower !== 'number' ||
    !Number.isFinite(lower) ||
    typeof upper !== 'number' ||
    !Number.isFinite(upper)
  ) {
    return undefined
  }
  return { lower, upper }
}

/**
 * Map compact `forecast` rows to chart series.
 * Throws when a row has no finite chart price (`price ?? value`).
 */
export function mapCompactForecastToSeries(rows: CompactForecastRow[]): CompactForecastSeries {
  const times: number[] = []
  const values: number[] = []
  const lower: number[] = []
  const upper: number[] = []

  for (const row of rows) {
    const price = chartPriceFromCompactRow(row)
    if (price === undefined) {
      throw new Error('compact forecast row has no finite chart price')
    }
    if (row.time == null || row.time === '') {
      throw new Error('compact forecast row is missing time')
    }
    times.push(toUtcSec(row.time))
    values.push(price)
    const bounds = rowIntervalBounds(row)
    if (bounds) {
      lower.push(bounds.lower)
      upper.push(bounds.upper)
    }
  }

  const hasBounds = lower.length === values.length && upper.length === values.length && values.length > 0
  return hasBounds ? { times, values, lower, upper } : { times, values }
}

/** The path of a forecast, or null if the answer has no prices to draw. */
function forecastSeries(forecast: ForecastPayload): CompactForecastSeries | null {
  try {
    const series = mapCompactForecastToSeries(forecast.forecast ?? [])
    return series.values.length ? series : null
  } catch {
    return null
  }
}

/** The forecast and its range as curves of the chart. */
export function forecastCurves(forecast: ForecastPayload | undefined): ChartOverlay[] {
  const series = forecast && forecastSeries(forecast)
  if (!series) return []
  const curve = (name: string, values: number[] | undefined, look: Pick<ChartOverlay, 'color' | 'lineStyle'>) =>
    values ? [{ name, points: values.map((value, index) => ({ time: series.times[index], value })), ...look }] : []
  return [
    ...curve('forecast', series.values, { color: '#60a5fa' }),
    ...curve('lower', series.lower, { color: '#64748b', lineStyle: 'dashed' }),
    ...curve('upper', series.upper, { color: '#64748b', lineStyle: 'dashed' }),
  ]
}

const twoDigits = (value: number) => String(Number(value.toPrecision(2)))

/** How a forecast from the past fits the finished bars since then, in words. Null if none has finished yet. */
export function forecastCheck(forecast: ForecastPayload, finished: HistoryBar[]): string | null {
  const series = forecastSeries(forecast)
  const start = forecast.last_price
  if (!series || start === undefined) return null
  const closes = new Map(finished.map((bar) => [Math.floor(bar.time), bar.close]))
  const seen = series.values.flatMap((value, index) => {
    const close = closes.get(series.times[index])
    return close === undefined ? [] : [{ value, close, lower: series.lower?.[index], upper: series.upper?.[index] }]
  })
  const last = seen.at(-1)
  if (!last) return null

  const { value, close, lower, upper } = last
  const price = (number: number) => number.toFixed(forecast.digits ?? 5)
  const range = lower === undefined || upper === undefined ? '' : close >= lower && close <= upper ? ', inside the range' : ', outside the range'
  const context = forecast.forecast_vs_last_price
  const direction = !context?.direction_actionable
    ? ''
    : ` Direction ${Math.sign(value - start) === Math.sign(close - start) ? 'right' : 'wrong'}.`
  const meanError = (guess: (bar: (typeof seen)[number]) => number) =>
    twoDigits(seen.reduce((total, bar) => total + Math.abs(guess(bar) - bar.close), 0) / seen.length)
  return (
    `After ${seen.length} of ${series.values.length} bars: forecast ${price(value)}, price ${price(close)}${range}.${direction}` +
    ` Mean error ${meanError((bar) => bar.value)}, and ${meanError(() => start)} if the price had stayed the same.`
  )
}

export function outputWarningMessage(warning: OutputWarningLike): string {
  return typeof warning === 'string' ? warning : warning.message || warning.code || ''
}

export type ResultFeedback = {
  tone: 'success' | 'warning' | 'error'
  summary: string
  details: string[]
}

/** What a forecast says, and what speaks against trusting it. */
export function forecastResultFeedback(result: ForecastPayload): ResultFeedback {
  const context = result.forecast_vs_last_price
  const end = result.forecast?.at(-1)
  const price = (value: number) => value.toFixed(result.digits ?? 5)
  const level = end && chartPriceFromCompactRow(end)
  const bounds = end && rowIntervalBounds(end)
  const change = context?.horizon_delta_pct
  const statuses = [
    level === undefined ? null : `${price(level)} at the end${change == null ? '' : ` (${formatSignedPercent(change, 2)})`}`,
    context?.direction_actionable ? `Direction: ${context.direction}` : 'No clear direction',
    bounds && result.ci_alpha
      ? `${Number((100 * (1 - result.ci_alpha)).toFixed(1))}% range ${price(bounds.lower)} to ${price(bounds.upper)}`
      : 'No range',
  ]
  const details = [
    ...(result.warnings ?? []).map(outputWarningMessage),
    ...(result.trust_blockers ?? []).map((blocker) => `Caution: ${inWords(blocker)}`),
  ]
  const uniqueDetails = [...new Set(details.filter(Boolean))]
  return {
    tone: uniqueDetails.length ? 'warning' : 'success',
    summary: statuses.filter(Boolean).join(' · '),
    details: uniqueDetails,
  }
}

/** The outcome of a backtest: what it recommends, then what went wrong. */
export function backtestResultFeedback(result: BacktestResult): ResultFeedback {
  const { status = 'complete', recommendation } = result
  const warnings = (result.warnings ?? []).map(outputWarningMessage)
  // Without a method that beats the benchmark, no forecast is worth acting on.
  const convincing = status === 'complete' && !warnings.length && recommendation?.beats_benchmark === true
  return {
    tone: status === 'failed' ? 'error' : convincing ? 'success' : 'warning',
    summary: recommendation?.explanation ?? `Backtest: ${inWords(status)}`,
    details: [...new Set(warnings.filter(Boolean))],
  }
}

export function backtestVerdict(row: BacktestMethodRow): string | null {
  return row.verdict ? inWords(row.verdict) : null
}

export type Evidence = 'good' | 'bad' | 'unclear'

/** A hit rate tells something only if chance (50%) lies outside its 95% range. */
export function directionEvidence(row: BacktestMethodRow): Evidence {
  if ((row.directional_accuracy_low_95 ?? 0) > 0.5) return 'good'
  if ((row.directional_accuracy_high_95 ?? 1) < 0.5) return 'bad'
  return 'unclear'
}
