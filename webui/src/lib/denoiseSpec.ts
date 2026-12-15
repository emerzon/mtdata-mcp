/**
 * Pure helpers for chart-workspace denoise specs (history API query shape).
 */

import type { DenoiseMethodInfo, DenoiseSpecUI, ParamDef } from '../types'
import { coerceParamValue } from './toolCatalog'

export function denoiseParamText(value: unknown): string {
  return Array.isArray(value) ? JSON.stringify(value) : String(value ?? '')
}

/** Keep draft text intact while editing decimals, exponents and JSON arrays. */
export function parseDenoiseParams(draft: Record<string, unknown>, defs: ParamDef[]) {
  const params = { ...draft }
  const errors: Record<string, string> = {}
  for (const def of defs) {
    const { name, type, minimum, maximum } = def
    const text = denoiseParamText(draft[name]).trim()
    if (!text) {
      if (def.required) errors[name] = 'Required'
      if (draft[name] !== null) delete params[name]
      continue
    }
    const value = coerceParamValue(text, type)
    if (def.choices && !def.choices.includes(text)) {
      errors[name] = 'Select a supported value.'
    } else if (type === 'boolean' && typeof value !== 'boolean') {
      errors[name] = 'Select true or false.'
    } else if (type === 'number_or_pair' && Array.isArray(value)) {
      if (value.length !== 2 || !value.every(Number.isFinite)) errors[name] = 'Enter two numbers, e.g. [0.1, 0.3].'
    } else if (type.endsWith('_or_auto') && text === 'auto') {
      params[name] = text
      continue
    } else if (type === 'integer' || type === 'integer_or_auto') {
      if (!/^[+-]?\d+(?:\.0+)?$/.test(text) || !Number.isSafeInteger(Number(text))) {
        errors[name] = 'Enter a whole number.'
      }
    } else if (type.startsWith('number') || type === 'integer_or_fraction') {
      if (!/^[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$/i.test(text) || !Number.isFinite(Number(text))) {
        errors[name] = 'Enter a finite number.'
      }
    }
    if (!errors[name] && minimum !== undefined && Number(text) < minimum) errors[name] = `Minimum: ${minimum}`
    if (!errors[name] && maximum !== undefined && Number(text) > maximum) errors[name] = `Maximum: ${maximum}`
    params[name] = !Array.isArray(value) && (type.startsWith('number') || type.startsWith('integer'))
      ? Number(text) : value
  }
  return { params, errors }
}

type Causality = NonNullable<DenoiseSpecUI['causality']>

export function denoiseCausalities(meta?: DenoiseMethodInfo): Causality[] {
  const modes: Causality[] = ['causal', 'zero_phase']
  return modes.filter(mode => {
    if (mode === 'causal' && (meta?.requires_causality_opt_in || meta?.supports_causal === false)) return false
    return meta?.supports?.causality?.includes(mode) ?? true
  })
}

export function defaultDenoiseCausality(
  methodMeta?: DenoiseMethodInfo | null
): 'causal' | 'zero_phase' | undefined {
  if (!methodMeta) return undefined
  const modes = denoiseCausalities(methodMeta)
  const preferred = methodMeta.defaults?.causality
  return preferred && modes.includes(preferred) ? preferred : modes[0]
}

export function denoiseNeedsMetadata(spec?: DenoiseSpecUI | null): boolean {
  return Boolean(spec?.method && spec.causality !== 'causal' && spec.causality !== 'zero_phase')
}

/**
 * Ensure a stored/loaded denoise spec includes causality before history requests.
 * Older UI saves only sent `{ method, params }` which 400s for non-causal methods.
 */
export function ensureChartDenoiseCausality(
  spec?: DenoiseSpecUI | null,
  methods: DenoiseMethodInfo[] = []
): DenoiseSpecUI | undefined {
  const name = spec?.method?.trim()
  if (!name || name.toLowerCase() === 'none') return undefined
  if (!denoiseNeedsMetadata(spec)) return spec ?? undefined
  const meta = methods.find((item) => item.method.toLowerCase() === name.toLowerCase())
  if (!meta) return spec ?? undefined
  return {
    ...spec,
    method: name,
    params: spec?.params ?? {},
    when: spec?.when ?? 'post_ti',
    causality: defaultDenoiseCausality(meta),
    keep_original: spec?.keep_original ?? true,
  }
}
