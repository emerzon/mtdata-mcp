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
  ForecastPayload,
  HistoryBar,
  OutputWarningLike,
} from '../types'

/** The path of a forecast with its range, or nothing if the answer has no prices to draw. */
function forecastPath({ forecast = [] }: ForecastPayload) {
  const path = forecast.map((row) => ({
    time: toUtcSec(row.time),
    value: row.price ?? row.value,
    lower: row.lower_price ?? row.lower,
    upper: row.upper_price ?? row.upper,
  }))
  // A forecast of returns has no prices.
  return path.every((point) => typeof point.value === 'number') ? path as { time: number; value: number; lower?: number; upper?: number }[] : []
}

/** The forecast and its range as curves of the chart. */
export function forecastCurves(forecast: ForecastPayload | undefined): ChartOverlay[] {
  const path = forecast ? forecastPath(forecast) : []
  const curve = (name: 'value' | 'lower' | 'upper', look: Pick<ChartOverlay, 'name' | 'color' | 'lineStyle'>) => {
    const points = path.flatMap(({ time, [name]: value }) => (value == null ? [] : [{ time, value }]))
    return points.length ? [{ ...look, points }] : []
  }
  return [
    ...curve('value', { name: 'forecast', color: '#60a5fa' }),
    ...curve('lower', { name: 'lower', color: '#64748b', lineStyle: 'dashed' }),
    ...curve('upper', { name: 'upper', color: '#64748b', lineStyle: 'dashed' }),
  ]
}

const twoDigits = (value: number) => String(Number(value.toPrecision(2)))

/** How a forecast from the past fits the finished bars since then, in words. Null if none has finished yet. */
export function forecastCheck(forecast: ForecastPayload, finished: HistoryBar[]): string | null {
  const path = forecastPath(forecast)
  const closes = new Map(finished.map((bar) => [bar.time, bar.close]))
  const seen = path.flatMap((point) => {
    const close = closes.get(point.time)
    return close === undefined ? [] : [{ ...point, close }]
  })
  const start = forecast.current_price ?? forecast.last_price
  const last = seen.at(-1)
  if (!last || start === undefined) return null

  const { value, close, lower, upper } = last
  const price = (number: number) => number.toFixed(forecast.digits ?? 5)
  const range = lower == null || upper == null ? '' : close >= lower && close <= upper ? ', inside the range' : ', outside the range'
  const context = forecast.forecast_vs_last_price
  const direction = !context?.direction_actionable
    ? ''
    : ` Direction ${Math.sign(value - start) === Math.sign(close - start) ? 'right' : 'wrong'}.`
  const meanError = (guess: (bar: (typeof seen)[number]) => number) =>
    twoDigits(seen.reduce((total, bar) => total + Math.abs(guess(bar) - bar.close), 0) / seen.length)
  return (
    `After ${seen.length} of ${path.length} bars: forecast ${price(value)}, price ${price(close)}${range}.${direction}` +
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
  const end = forecastPath(result).at(-1)
  const price = (value: number) => value.toFixed(result.digits ?? 5)
  const start = result.current_price ?? result.last_price
  const change = context?.horizon_delta_pct
  const statuses = [
    end && `${price(end.value)} at the end`
      + (change == null || start == null ? '' : ` (${formatSignedPercent(change)} from ${price(start)})`),
    context?.direction_actionable ? `Direction: ${context.direction}` : 'No clear direction',
    end?.lower != null && end.upper != null && result.ci_alpha
      ? `${Number((100 * (1 - result.ci_alpha)).toFixed(1))}% range ${price(end.lower)} to ${price(end.upper)}`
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
