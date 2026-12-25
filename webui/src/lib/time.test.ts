import { describe, expect, it } from 'vitest'
import { epochFormatter, toUtcSec } from './time'

describe('toUtcSec', () => {
  it('passes through finite epoch seconds', () => {
    expect(toUtcSec(1_700_000_000)).toBe(1_700_000_000)
    expect(toUtcSec(1_700_000_000.9)).toBe(1_700_000_000)
  })

  it('parses date-only and datetime strings as UTC', () => {
    expect(toUtcSec('2024-01-02')).toBe(Date.parse('2024-01-02T00:00:00Z') / 1000)
    expect(toUtcSec('2024-01-02 15:30')).toBe(Date.parse('2024-01-02T15:30:00Z') / 1000)
    expect(toUtcSec('2024-01-02 15:30:45')).toBe(Date.parse('2024-01-02T15:30:45Z') / 1000)
  })

  it('rejects invalid strings', () => {
    expect(() => toUtcSec('not-a-date')).toThrow(/Invalid date/)
  })
})

describe('epochFormatter', () => {
  const formatEpochTime = (epoch: number, zone: string) =>
    epochFormatter(zone, { hour: '2-digit', minute: '2-digit', second: '2-digit', hourCycle: 'h23' })(epoch)

  it('formats epoch seconds in the requested IANA timezone', () => {
    // 2024-06-01 12:00:00 UTC
    const epoch = Date.parse('2024-06-01T12:00:00Z') / 1000
    const utc = formatEpochTime(epoch, 'UTC')
    expect(utc).toMatch(/12:00:00/)

    const ny = formatEpochTime(epoch, 'America/New_York')
    // EDT (UTC-4) → 08:00:00
    expect(ny).toMatch(/08:00:00/)
  })

  it('formats the clock of most forex brokers, also around the American clock changes', () => {
    const at = (iso: string) => formatEpochTime(Date.parse(iso) / 1000, 'America/New_York+7')
    // The trading day starts when it is 17:00 in New York.
    expect(at('2026-03-06T22:00:00Z')).toMatch(/00:00:00/)
    expect(at('2026-03-10T21:00:00Z')).toMatch(/00:00:00/)
    // New York jumps from 02:00 to 03:00 at 07:00 UTC on 8 March.
    expect(at('2026-03-08T06:59:59Z')).toMatch(/08:59:59/)
    expect(at('2026-03-08T07:00:00Z')).toMatch(/10:00:00/)
  })

  it('still rejects zones that nobody knows', () => {
    expect(() => epochFormatter('America/New_York+8', {})(0)).toThrow()
  })
})
