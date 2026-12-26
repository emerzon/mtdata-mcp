/** The catalog of tools, and their JSON Schemas as forms. */

import type { ParamDef } from '../types'

export type JsonSchema = {
  type?: string
  description?: string
  default?: unknown
  const?: string
  enum?: string[]
  minimum?: number
  exclusiveMinimum?: number
  maximum?: number
  exclusiveMaximum?: number
  properties?: Record<string, JsonSchema>
  required?: string[]
  items?: JsonSchema
  anyOf?: JsonSchema[]
  oneOf?: JsonSchema[]
  $ref?: string
  $defs?: Record<string, JsonSchema>
}

export type ToolCatalogEntry = {
  name: string
  category?: string
  description?: string
  surface?: 'dedicated_ui' | 'generic_runner' | 'intentional_omit'
  input_schema?: JsonSchema
  safety?: {
    requires_confirmation?: boolean
    requires_bearer_auth?: boolean
    is_live_trade_mutation?: boolean
    omit_rationale?: string
    warning?: string
  }
  enabled?: boolean
  enable_env?: string
  why_disabled?: string
}

/** One field for each parameter of a tool. */
export function toolFields(schema: JsonSchema = {}): ParamDef[] {
  const resolve = (property: JsonSchema): JsonSchema =>
    property.$ref ? { ...schema.$defs?.[property.$ref.split('/').at(-1)!], ...property } : property

  /** Such as "string | list". */
  const typeOf = (raw: JsonSchema): string => {
    const { anyOf, oneOf, ...property } = resolve(raw)
    const options = anyOf ?? oneOf
    if (options) return options.map(typeOf).join(' | ')
    return property.type ?? (property.properties ? 'object' : property.enum || property.const ? 'string' : 'any')
  }

  /** All values that fit, if the schema names every one of them. */
  const choicesOf = (raw: JsonSchema): string[] | undefined => {
    const { anyOf, oneOf, ...property } = resolve(raw)
    const options = (anyOf ?? oneOf)?.map(choicesOf)
    if (options) return options.every((option) => option !== undefined) ? options.flat() : undefined
    return property.const === undefined ? property.enum : [property.const]
  }

  return Object.entries(schema.properties ?? {}).map(([name, raw]) => {
    const { default: preset, description, minimum, exclusiveMinimum, maximum, exclusiveMaximum } = resolve(raw)
    return {
      name,
      type: typeOf(raw),
      choices: choicesOf(raw),
      required: schema.required?.includes(name),
      default: preset,
      description,
      minimum,
      exclusiveMinimum,
      maximum,
      exclusiveMaximum,
    }
  })
}

/** What a form starts with. Whatever else has a default shows it, and leaves it to the server. */
export function toolPresets(fields: ParamDef[], chart: { symbol: string; timeframe: string }): Record<string, string> {
  const presets: Record<string, string> = {}
  for (const { name, default: preset } of fields) {
    if (name === 'symbol' && preset == null && chart.symbol) presets.symbol = chart.symbol
    // H1 is what tools take if nothing else is known. Another default, such as D1 for pivots, has a reason.
    if (name === 'timeframe' && (preset == null || preset === 'H1')) presets.timeframe = chart.timeframe
    if (name === 'dry_run') presets.dry_run = 'true'
  }
  return presets
}

export function filterToolCatalog(
  tools: ToolCatalogEntry[],
  opts: { search?: string; category?: string } = {}
): ToolCatalogEntry[] {
  const search = (opts.search ?? '').trim().toLowerCase()
  const category = (opts.category ?? '').trim().toLowerCase()
  return tools.filter((tool) => {
    if (category && String(tool.category || '').toLowerCase() !== category) return false
    if (!search) return true
    const hay = [tool.name, tool.category, tool.description]
      .map((part) => String(part || '').toLowerCase())
      .join(' ')
    return hay.includes(search)
  })
}

export function uniqueCategories(tools: ToolCatalogEntry[]): string[] {
  return [...new Set(tools.map((tool) => tool.category ?? '').filter(Boolean))].sort()
}

export function formatToolResult(result: unknown): string {
  return typeof result === 'string' ? result : JSON.stringify(result, null, 2) ?? ''
}

export function toolIsRunnable(tool: ToolCatalogEntry): boolean {
  return tool.surface !== 'intentional_omit' && tool.enabled !== false
}
