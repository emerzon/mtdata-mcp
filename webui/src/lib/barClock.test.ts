import { TickMarkType } from 'lightweight-charts'
import { describe, expect, it } from 'vitest'
import { barClock, knownZone } from './barClock'

const at = (iso: string) => Date.parse(iso) / 1000
const { Year, Month, DayOfMonth, Time } = TickMarkType

describe('dates of daily and longer bars', () => {
  // The day of this broker began at 22:00 UTC of the day before.
  const monday = at('2026-12-20T22:00:00Z')

  it.each(['America/Chicago', 'Europe/Berlin', 'UTC'])('are those of the broker, also on the clock of %s', (zone) => {
    const { label, tick } = barClock('D1', zone, 'Europe/Athens')
    expect(label(monday)).toBe('Mon, 21 Dec 2026')
    expect([tick(monday, DayOfMonth), tick(monday, Month), tick(monday, Year)]).toEqual(['21', 'Dec', '2026'])
  })

  it('are months for monthly bars', () => {
    const december = at('2026-11-30T22:00:00Z')
    expect(barClock('MN1', 'America/Chicago', 'Europe/Athens').label(december)).toBe('Dec 2026')
  })
})

describe('times of shorter bars', () => {
  it('are on the chosen clock, with the year', () => {
    const noon = at('2026-12-22T14:00:00Z')
    expect(barClock('H1', 'UTC', 'Europe/Athens').label(noon)).toBe('Tue, 22 Dec 2026, 14:00')
    expect(barClock('H1', 'America/Chicago', 'Europe/Athens').label(noon)).toBe('Tue, 22 Dec 2026, 08:00')
  })

  it('stand on the axis without what the neighbours tell', () => {
    const midnight = at('2026-12-22T00:00:00Z')
    const utc = barClock('H1', 'UTC', 'UTC')
    expect([utc.tick(midnight, DayOfMonth), utc.tick(midnight + 7200, Time)]).toEqual(['22 Dec', '02:00'])
    expect(barClock('H1', 'America/Chicago', 'UTC').tick(midnight, DayOfMonth)).toBe('21 Dec, 18:00')
    expect(utc.tick(at('2027-01-03T22:00:00Z'), Year)).toBe('3 Jan 2027')
  })
})

describe('the zone of the broker', () => {
  it.each([
    ['America/New_York+7', undefined, 'America/New_York+7'], ['Europe/Athens', 7200, 'Europe/Athens'],
    ['UTC+02:00', 7200, '+02:00'], ['Broker time', 19800, '+05:30'], [undefined, -10800, '-03:00'],
    ['Broker time', undefined, undefined], [undefined, undefined, undefined],
  ])('is known for the name %s and an offset of %s s', (name, offset, zone) => expect(knownZone(name, offset)).toBe(zone))
})
