import type { DenoiseSpecUI, ForecastPriceBody, MethodInfo, ParamDef } from '../types'
import { isRecord } from './storage'
import { readText, readValues, valueText } from './typedText'

export const HORIZON: ParamDef = { name: 'horizon', type: 'integer', required: true, minimum: 1, maximum: 500 }
export const LOOKBACK: ParamDef = { name: 'lookback', type: 'integer', minimum: 1, maximum: 100_000 }
export const STEPS: ParamDef = { name: 'steps', type: 'integer', minimum: 1, maximum: 200 }
export const SPACING: ParamDef = { name: 'spacing', type: 'integer', minimum: 1, maximum: 10_000 }
export const CI_ALPHA: ParamDef = { name: 'ci_alpha', type: 'number', required: true, minimum: 0, maximum: 0.5 }
/** Blank means the average of the account's own past deals in the symbol. */
export const COMMISSION: ParamDef = { name: 'commission_bps_per_side', type: 'number', minimum: 0 }

/** Numbers and method parameters stand here as they were typed. */
export type ForecastSettings = {
  method: string
  horizon: string
  lookback: string
  quantity: 'price' | 'return'
  ci_alpha: string
  paramsByMethod: Record<string, Record<string, unknown>>
  denoise?: DenoiseSpecUI
}

export const DEFAULT_FORECAST_SETTINGS: ForecastSettings = {
  method: 'ensemble',
  horizon: '12',
  lookback: '',
  quantity: 'price',
  ci_alpha: '0.1',
  paramsByMethod: {},
}

/** Before version 2, everything was stored as soon as the panel opened. */
const STORED_VERSION = 2

function normalizeParamsByMethod(value: unknown): Record<string, Record<string, unknown>> {
  if (!isRecord(value)) return {}
  const normalized: Record<string, Record<string, unknown>> = {}
  for (const [method, params] of Object.entries(value)) {
    if (isRecord(params) && Object.keys(params).length) normalized[method] = { ...params }
  }
  return normalized
}

/** Read stored settings. What does not fit falls back to its default. */
export function normalizeForecastSettings(saved?: unknown): ForecastSettings {
  const stored = isRecord(saved) ? saved : {}
  // Theta was the default then, so nobody can tell who had chosen it.
  const wasDefault = stored.version !== STORED_VERSION && stored.method === 'theta'
  const text = (rule: ParamDef, preset: string) => {
    const typed = valueText(stored[rule.name])
    return typed && !readText(typed, rule).error ? typed : preset
  }
  const { method, horizon, lookback, ci_alpha } = DEFAULT_FORECAST_SETTINGS
  const paramsByMethod = normalizeParamsByMethod(stored.paramsByMethod)
  // Once, parameters were not stored by method.
  const flat = isRecord(stored.params) ? stored.params : isRecord(stored.methodParams) ? stored.methodParams : {}
  if (typeof stored.method === 'string' && Object.keys(flat).length) paramsByMethod[stored.method] ??= { ...flat }
  return {
    method: typeof stored.method === 'string' && !wasDefault ? stored.method : method,
    horizon: text(HORIZON, horizon),
    lookback: text(LOOKBACK, lookback),
    quantity: stored.quantity === 'return' ? 'return' : 'price',
    ci_alpha: text(CI_ALPHA, ci_alpha),
    paramsByMethod,
    denoise: isRecord(stored.denoise) ? (stored.denoise as DenoiseSpecUI) : undefined,
  }
}

/** What to store: only the user's own choices, so that a better default reaches everyone else. */
export function changedForecastSettings(settings: ForecastSettings): Record<string, unknown> {
  const isDefault = (name: string, value: unknown) =>
    JSON.stringify(value) === JSON.stringify(DEFAULT_FORECAST_SETTINGS[name as keyof ForecastSettings])
  return { version: STORED_VERSION, ...Object.fromEntries(Object.entries(settings).filter(([name, value]) => !isDefault(name, value))) }
}

/** The request that the settings describe, or which fields have to be corrected first. */
export function forecastRequest(settings: ForecastSettings, definitions: ParamDef[]) {
  const { method, quantity, denoise } = settings
  const numbers = readValues(settings, [HORIZON, LOOKBACK, CI_ALPHA])
  const params = readKnown(settings.paramsByMethod[method], definitions)
  const { horizon, lookback, ci_alpha } = numbers.values as Partial<Record<string, number>>
  const body: Omit<ForecastPriceBody, 'symbol'> = {
    method, horizon, lookback, ci_alpha, quantity, params: params.values, denoise,
  }
  return { body, errors: { ...numbers.errors, ...params.errors } }
}

/** Set one field of a form. An emptied field is removed. */
export function withText(draft: Record<string, unknown>, name: string, text: string): Record<string, unknown> {
  const next = { ...draft }
  if (text.trim()) next[name] = text
  else delete next[name]
  return next
}

export function withMethodText(
  paramsByMethod: Record<string, Record<string, unknown>>,
  method: string,
  name: string,
  text: string
): Record<string, Record<string, unknown>> {
  const next = { ...paramsByMethod }
  const methodParams = withText(next[method] ?? {}, name, text)
  if (Object.keys(methodParams).length) next[method] = methodParams
  else delete next[method]
  return next
}

/** Parameters that every selected method declares with the same input type. */
export function sharedBacktestParamDefs(
  selectedMethods: string[],
  catalog: MethodInfo[]
): ParamDef[] {
  if (!selectedMethods.length) return []
  const selected = selectedMethods.map((name) => catalog.find((method) => method.method === name))
  if (selected.some((method) => !method)) return []
  const [first, ...rest] = selected as MethodInfo[]
  return first.params.filter((definition) =>
    rest.every((method) =>
      method.params.some(
        (candidate) => candidate.name === definition.name && candidate.type === definition.type
      )
    )
  )
}

/** Read the parameters that the catalog knows. Others can be left over from an earlier version. */
function readKnown(draft: Record<string, unknown> | undefined, definitions: ParamDef[]) {
  const names = definitions.map((definition) => definition.name)
  const known = Object.fromEntries(Object.entries(draft ?? {}).filter(([name]) => names.includes(name)))
  const { values, errors } = readValues(known, definitions)
  return { values: Object.keys(values).length ? values : undefined, errors }
}

/** The parameters of a backtest: shared ones that every selected method has, and those of single methods. */
export function scopedBacktestParams(
  selectedMethods: string[],
  catalog: MethodInfo[],
  sharedParams: Record<string, unknown>,
  paramsByMethod: Record<string, Record<string, unknown>>
) {
  const shared = readKnown(sharedParams, sharedBacktestParamDefs(selectedMethods, catalog))
  const perMethod: Record<string, Record<string, unknown>> = {}
  const errors = { ...shared.errors }
  for (const { method, params } of catalog.filter((item) => selectedMethods.includes(item.method))) {
    const own = readKnown(paramsByMethod[method], params)
    if (own.values) perMethod[method] = own.values
    for (const [name, error] of Object.entries(own.errors)) errors[`${method}.${name}`] = error
  }
  return {
    params: shared.values,
    params_per_method: Object.keys(perMethod).length ? perMethod : undefined,
    errors,
  }
}
