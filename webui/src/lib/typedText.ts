import type { ParamDef } from '../types'

/**
 * Fields keep what is typed as text. This module reads the text when a request is built, and says what is wrong with
 * it. A field that converts at every key changes what is typed: "0." becomes 0, and the next key makes 5 of 0.05.
 */
export type ValueRule = Pick<
  ParamDef,
  'type' | 'choices' | 'required' | 'minimum' | 'exclusiveMinimum' | 'maximum' | 'exclusiveMaximum'
>

export type Reading<T = unknown> = {
  /** Missing if the field is empty or wrong. */
  value?: T
  error?: string
}

/** How a value stands in its field. */
export function valueText(value: unknown): string {
  return value !== null && typeof value === 'object' ? JSON.stringify(value) : String(value ?? '')
}

function readNumber(text: string): number | undefined {
  const value = /^[+-]?(\d+\.?\d*|\.\d+)(e[+-]?\d+)?$/i.test(text) ? Number(text) : NaN
  return Number.isFinite(value) ? value : undefined
}

/** Integers that JavaScript would round, such as large tickets and magic numbers, stay text. */
function readInteger(text: string): number | string | undefined {
  if (!/^[+-]?\d+(\.0+)?$/.test(text)) return undefined
  return Number.isSafeInteger(Number(text)) ? Number(text) : text
}

export function readBoolean(value: unknown): boolean | undefined {
  const text = valueText(value).trim().toLowerCase()
  if (['true', '1', 'yes', 'on'].includes(text)) return true
  if (['false', '0', 'no', 'off'].includes(text)) return false
  return undefined
}

function readJson(text: string): unknown {
  try {
    return JSON.parse(text)
  } catch {
    return undefined
  }
}

/** A JSON list, or single values between commas. */
function readList(text: string): unknown[] | undefined {
  const list = readJson(text)
  if (Array.isArray(list)) return list
  if (/^[[{]/.test(text)) return undefined
  return text.split(',').map((item) => item.trim()).filter(Boolean).map((item) => readNumber(item) ?? item)
}

function readPair(text: string): unknown[] | undefined {
  const pair = readList(text)
  return pair?.length === 2 && pair.every(Number.isFinite) ? pair : undefined
}

function readObject(text: string): unknown {
  const value = readJson(text)
  return value !== null && typeof value === 'object' && !Array.isArray(value) ? value : undefined
}

function readAny(text: string): unknown {
  const value = readInteger(text) ?? readNumber(text) ?? readJson(text)
  return value === undefined ? text : value
}

/** What a type may hold, the most specific first. The first one that fits the text decides. */
const READERS: Record<string, { read: (text: string) => unknown; hint?: string }> = {
  null: { read: (text) => (/^(null|none)$/i.test(text) ? null : undefined) },
  auto: { read: (text) => (text.toLowerCase() === 'auto' ? 'auto' : undefined) },
  integer: { read: readInteger, hint: 'Enter a whole number.' },
  number: { read: readNumber, hint: 'Enter a number, such as 0.5.' },
  boolean: { read: readBoolean, hint: 'Enter true or false.' },
  pair: { read: readPair, hint: 'Enter one number, or two such as [0.1, 0.3].' },
  object: { read: readObject, hint: 'Enter a JSON object, such as {"alpha": 0.1}.' },
  list: { read: readList, hint: 'Enter a list, such as 1, 2, 3.' },
  'json list': { read: (text) => (text.startsWith('[') ? readJson(text) : undefined) },
  any: { read: readAny },
  string: { read: (text) => text },
}

/** Method catalogs write Python names, the filter catalog names such as integer_or_auto, and tools JSON Schema. */
const OTHER_NAMES: Record<string, string> = {
  int: 'integer', float: 'number', fraction: 'number', bool: 'boolean', str: 'string',
  array: 'list', tuple: 'list', dict: 'object', json: 'object',
}

function kindsOf(type: string): string[] {
  const names = type.toLowerCase().replace(/\[[^|]*\]/g, '').split(/\s*\|\s*|_or_/)
  const kinds = names.map((name) => OTHER_NAMES[name] ?? name).map((name) => (name in READERS ? name : 'any'))
  // Where a text is allowed, "a, b" stays one, and only brackets make a list.
  if (kinds.includes('string') && kinds.includes('list')) kinds[kinds.indexOf('list')] = 'json list'
  return Object.keys(READERS).filter((kind) => kinds.includes(kind))
}

function rangeError(value: number, rule: ValueRule): string | undefined {
  const { minimum = -Infinity, exclusiveMinimum = -Infinity, maximum = Infinity, exclusiveMaximum = Infinity } = rule
  if (value < minimum) return `At least ${minimum}.`
  if (value <= exclusiveMinimum) return `More than ${exclusiveMinimum}.`
  if (value > maximum) return `At most ${maximum}.`
  if (value >= exclusiveMaximum) return `Less than ${exclusiveMaximum}.`
  return undefined
}

export function readText<T = unknown>(text: string, rule: ValueRule): Reading<T> {
  const typed = text.trim()
  if (!typed) return rule.required ? { error: 'Required.' } : {}
  if (rule.choices?.length) {
    return rule.choices.includes(typed) ? { value: typed as T } : { error: 'Choose one of the values.' }
  }
  const kinds = kindsOf(rule.type)
  for (const kind of kinds) {
    const value = READERS[kind].read(typed)
    if (value === undefined) continue
    const error = kind === 'integer' || kind === 'number' ? rangeError(Number(value), rule) : undefined
    return error ? { error } : { value: value as T }
  }
  return { error: kinds.map((kind) => READERS[kind].hint).find(Boolean) ?? 'This value does not fit.' }
}

/** Read all fields of a form. Values without a definition stay as they are. */
export function readValues(draft: Record<string, unknown>, defs: ParamDef[]) {
  const values = { ...draft }
  const errors: Record<string, string> = {}
  for (const def of defs) {
    if (draft[def.name] === null) continue // stored on purpose, unlike an empty field
    const { value, error } = readText(valueText(draft[def.name]), def)
    if (error) errors[def.name] = error
    if (value === undefined) delete values[def.name]
    else values[def.name] = value
  }
  return { values, errors }
}
