/** What the page asks for when it draws pivots, support and resistance. */

import type { ParamDef } from '../types'
import { readValues } from './typedText'

export const PIVOT_METHODS = ['classic', 'fibonacci', 'woodie', 'camarilla', 'demark'] as const
export type PivotMethod = (typeof PIVOT_METHODS)[number]

export const DEFAULT_PIVOT_METHOD: PivotMethod = 'classic'

/** The bar that the pivots come from. `auto` takes the one that traders of the timeframe look at. */
export const PIVOT_PERIODS = { auto: 'Auto', D1: 'Day', W1: 'Week', MN1: 'Month' } as const
export type PivotPeriod = keyof typeof PIVOT_PERIODS

/** Pivots of the last hour leave the price within a few bars, those of the last day hold for a day. */
export function pivotTimeframe(period: PivotPeriod, timeframe: string): string {
  if (period !== 'auto') return period
  return { D1: 'W1', W1: 'MN1', MN1: 'MN1' }[timeframe] ?? 'D1'
}

export const SR_FIELDS = {
  lookback: { name: 'lookback', type: 'integer', minimum: 100, maximum: 20_000 },
  min_touches: { name: 'min_touches', type: 'integer', minimum: 1, maximum: 50 },
  max_levels: { name: 'max_levels', type: 'integer', minimum: 1, maximum: 20 },
  /** In percent of the price: 0.15 means 0.15%. */
  tolerance_pct: { name: 'tolerance_pct', type: 'number', minimum: 0, maximum: 5 },
} satisfies Record<string, ParamDef>

/** As typed. The server chooses what is left empty: the tolerance, for example, follows the volatility. */
export type SupportResistanceControls = Record<keyof typeof SR_FIELDS, string>

export const DEFAULT_SR_CONTROLS: SupportResistanceControls = {
  lookback: '', min_touches: '', max_levels: '', tolerance_pct: '',
}

/** The entered values as numbers, or which fields have to be corrected first. */
export function readSrControls(controls: SupportResistanceControls) {
  const { values, errors } = readValues(controls, Object.values(SR_FIELDS))
  return { values: values as Partial<Record<keyof typeof SR_FIELDS, number>>, errors }
}
