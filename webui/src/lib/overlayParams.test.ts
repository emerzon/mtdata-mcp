import { describe, expect, it } from 'vitest'
import { DEFAULT_SR_CONTROLS, pivotTimeframe, readSrControls } from './overlayParams'

describe('pivotTimeframe', () => {
  it.each([
    ['auto', 'M5', 'D1'], ['auto', 'H1', 'D1'], ['auto', 'H12', 'D1'], ['auto', 'D1', 'W1'], ['auto', 'W1', 'MN1'],
    ['auto', 'MN1', 'MN1'], ['W1', 'M5', 'W1'], ['MN1', 'H1', 'MN1'],
  ] as const)('takes for %s on a chart of %s the last %s bar', (period, timeframe, expected) => {
    expect(pivotTimeframe(period, timeframe)).toBe(expected)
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
