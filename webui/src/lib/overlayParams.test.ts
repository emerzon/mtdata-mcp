import { describe, expect, it } from 'vitest'
import { DEFAULT_PIVOT_METHOD, DEFAULT_SR_CONTROLS, normalizePivotMethod, readSrControls } from './overlayParams'

describe('normalizePivotMethod', () => {
  it('defaults unknown methods to classic', () => {
    expect(normalizePivotMethod(undefined)).toBe(DEFAULT_PIVOT_METHOD)
    expect(normalizePivotMethod('nope')).toBe('classic')
  })

  it('accepts known methods case-insensitively', () => {
    expect(normalizePivotMethod('Fibonacci')).toBe('fibonacci')
    expect(normalizePivotMethod('demark')).toBe('demark')
  })
})

describe('support and resistance settings', () => {
  it('leaves every choice to the server until the user makes one', () => {
    expect(readSrControls(DEFAULT_SR_CONTROLS)).toEqual({ values: {}, errors: {} })
    expect(readSrControls({ ...DEFAULT_SR_CONTROLS, lookback: '500', tolerance_pct: '.2' }))
      .toEqual({ values: { lookback: 500, tolerance_pct: 0.2 }, errors: {} })
  })

  it('refuses values that the server would refuse', () => {
    const typed = { lookback: '50', min_touches: '0', max_levels: '21', tolerance_pct: '6' }
    expect(readSrControls(typed).errors)
      .toEqual({ lookback: 'At least 100.', min_touches: 'At least 1.', max_levels: 'At most 20.', tolerance_pct: 'At most 5.' })
  })
})
