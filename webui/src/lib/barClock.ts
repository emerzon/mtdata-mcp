import { TickMarkType } from 'lightweight-charts'
import { epochFormatter } from './time'

/** How the page writes the time of a bar. */
export type BarClock = {
  /** "Tue, 22 Dec 2026, 14:00", or for a day only its date. */
  label: (epochSeconds: number) => string
  /** The same for the axis, where the neighbours tell the rest. */
  tick: (epochSeconds: number, type: TickMarkType) => string
}

const DATE = { weekday: 'short', day: 'numeric', month: 'short', year: 'numeric' } as const
const MONTH = { month: 'short', year: 'numeric' } as const
const TIME = { hour: '2-digit', minute: '2-digit', hourCycle: 'h23' } as const
const DAY = { day: 'numeric', month: 'short' } as const

/**
 * Bars of a day and longer belong to a day of the broker. It often begins at 22:00 UTC of the day before, so no other
 * clock gives their date.
 */
export function barClock(timeframe: string, timeZone: string, brokerZone: string): BarClock {
  if (timeframe === 'D1' || timeframe === 'W1' || timeframe === 'MN1') {
    const text = (options: Intl.DateTimeFormatOptions) => epochFormatter(brokerZone, options)
    const [year, month, day] = [text({ year: 'numeric' }), text({ month: 'short' }), text({ day: 'numeric' })]
    return {
      label: text(timeframe === 'MN1' ? MONTH : DATE),
      tick: (epoch, type) => (type === TickMarkType.Year ? year : type === TickMarkType.Month ? month : day)(epoch),
    }
  }
  const [time, day, dayAndYear, dayAndTime] = [TIME, DAY, { ...DAY, year: 'numeric' } as const, { ...DAY, ...TIME }]
    .map((options) => epochFormatter(timeZone, options))
  return {
    label: epochFormatter(timeZone, { ...DATE, ...TIME }),
    tick: (epoch, type) => {
      if (type >= TickMarkType.Time) return time(epoch)
      if (type === TickMarkType.Year) return dayAndYear(epoch)
      // The chart starts new days at midnight UTC, which another clock may show as 18:00 of the day before.
      return time(epoch) === '00:00' ? day(epoch) : dayAndTime(epoch)
    },
  }
}

/** A zone that the browser knows, from the broker's name for it or its present distance from UTC. */
export function knownZone(name?: string, offsetSeconds?: number): string | undefined {
  const minutes = Math.abs(offsetSeconds ?? 0) / 60
  const digits = (value: number) => String(Math.floor(value)).padStart(2, '0')
  const offset = offsetSeconds === undefined
    ? undefined
    : `${offsetSeconds < 0 ? '-' : '+'}${digits(minutes / 60)}:${digits(minutes % 60)}`
  // The server writes a fixed distance as UTC+02:00.
  return [name?.replace(/^UTC(?=[+-])/, ''), offset].find((zone) => {
    try {
      return zone ? Boolean(epochFormatter(zone, {})(0)) : false
    } catch {
      return false
    }
  })
}
