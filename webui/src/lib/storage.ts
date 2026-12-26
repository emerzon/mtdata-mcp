/** What the browser keeps. Anything can stand there, so the callers have to check what they get. */

export function loadJSON(key: string): unknown {
  try {
    return JSON.parse(localStorage.getItem(key) ?? 'null') ?? undefined
  } catch {
    return undefined
  }
}

export function saveJSON(key: string, value: unknown): void {
  try {
    localStorage.setItem(key, JSON.stringify(value))
  } catch {
    // Browser privacy settings and quota limits must not prevent chart use.
  }
}

export function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

export function loadText(key: string): string {
  const value = loadJSON(key)
  return typeof value === 'string' ? value : ''
}

export function loadTexts(key: string): string[] {
  const value = loadJSON(key)
  return Array.isArray(value) ? value.filter((item) => typeof item === 'string') : []
}

/** The stored values that fit the preset, and the preset for all others. */
function fit<T>(preset: T, stored: unknown): T {
  if (!isRecord(preset)) return typeof stored === typeof preset ? (stored as T) : preset
  const values = isRecord(stored) ? stored : {}
  return Object.fromEntries(Object.entries(preset).map(([name, value]) => [name, fit(value, values[name])])) as T
}

/** What differs from the preset. */
function changes(preset: unknown, value: unknown): unknown {
  if (!isRecord(preset) || !isRecord(value)) return value === preset ? undefined : value
  const changed = Object.entries(value).map(([name, item]) => [name, changes(preset[name], item)])
  const kept = changed.filter(([, item]) => item !== undefined)
  return kept.length ? Object.fromEntries(kept) : undefined
}

export function loadSettings<T extends object>(key: string, preset: T): T {
  return fit(preset, loadJSON(key))
}

/** Keep only what the user has changed. A better preset of a later version then reaches everyone else. */
export function saveSettings<T extends object>(key: string, preset: T, settings: T): void {
  saveJSON(key, changes(preset, settings) ?? {})
}

/** Forget everything that this page has stored. */
export function clearStorage(): void {
  try {
    localStorage.clear()
  } catch {
    // See saveJSON.
  }
}
