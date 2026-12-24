export function formatDateTime(input: Date | number): string {
  const date = typeof input === 'number' ? new Date(input * 1000) : input
  return date.toISOString().slice(0, 19).replace('T', ' ')
}

export function toUtcSec(input: number | string): number {
  if (typeof input === 'number' && Number.isFinite(input)) return Math.floor(input)
  const s = String(input).trim()
  let iso = s.replace(' ', 'T')
  if (/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}$/.test(iso)) iso += ':00'
  if (/^\d{4}-\d{2}-\d{2}$/.test(iso)) iso += 'T00:00:00'
  if (!iso.endsWith('Z')) iso += 'Z'
  const ms = Date.parse(iso)
  if (Number.isNaN(ms)) throw new Error(`Invalid date string=${input}`)
  return Math.floor(ms / 1000)
}

/** The clock of most forex brokers. Intl has no such zone. */
const NEW_YORK_PLUS_7 = 'America/New_York+7'

/** Formats UTC seconds in an IANA zone or in America/New_York+7. Throws for unknown zones. */
export function epochFormatter(
  timeZone: string,
  options: Intl.DateTimeFormatOptions
): (epochSeconds: number) => string {
  if (timeZone !== NEW_YORK_PLUS_7) {
    const format = new Intl.DateTimeFormat(undefined, { ...options, timeZone })
    return (epochSeconds) => format.format(epochSeconds * 1000)
  }
  // Take what a clock in New York shows, add seven hours and format that as if it were UTC.
  const newYork = new Intl.DateTimeFormat('sv-SE', {
    timeZone: 'America/New_York',
    dateStyle: 'short',
    timeStyle: 'medium',
  })
  const format = new Intl.DateTimeFormat(undefined, { ...options, timeZone: 'UTC' })
  return (epochSeconds) => {
    const wallClock = Date.parse(`${newYork.format(epochSeconds * 1000).replace(' ', 'T')}Z`)
    return format.format(wallClock + 7 * 3_600_000)
  }
}

export function formatEpochTime(epochSeconds: number, timeZone: string): string {
  return epochFormatter(timeZone, {
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
    hourCycle: 'h23',
  })(epochSeconds)
}
