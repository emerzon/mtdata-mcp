import { describe, expect, it } from 'vitest'
import type { MethodInfo } from '../types'
import {
  DEFAULT_FORECAST_SETTINGS,
  changedForecastSettings,
  forecastRequest,
  normalizeForecastSettings,
  scopedBacktestParams,
  sharedBacktestParamDefs,
  withMethodText,
} from './forecastContracts'

const catalog: MethodInfo[] = [
  {
    method: 'arima',
    available: true,
    requires: [],
    description: 'ARIMA',
    params: [
      { name: 'p', type: 'int' },
      { name: 'alpha', type: 'float' },
    ],
  },
  {
    method: 'theta',
    available: true,
    requires: [],
    description: 'Theta',
    params: [{ name: 'alpha', type: 'float' }],
  },
  {
    method: 'naive',
    available: true,
    requires: [],
    description: 'Naive',
    params: [],
  },
]

describe('forecast method parameter ownership', () => {
  it('migrates a legacy flat map under its saved method only', () => {
    const arima = normalizeForecastSettings({ method: 'arima', params: { p: 2 } })
    expect(forecastRequest(arima, catalog[0].params).body.params).toEqual({ p: 2 })

    const naive = { ...arima, method: 'naive' }
    expect(forecastRequest(naive, catalog[2].params).body.params).toBeUndefined()
  })

  it('sanitizes a legacy cross-method leak saved under a parameterless method', () => {
    const naive = normalizeForecastSettings({ method: 'naive', params: { p: 2 } })
    expect(forecastRequest(naive, catalog[2].params).body.params).toBeUndefined()
  })

  it('retains separate values per method and removes empty inputs', () => {
    let params = withMethodText({}, 'arima', 'p', '2')
    params = withMethodText(params, 'theta', 'alpha', '0.')
    expect(params).toEqual({ arima: { p: '2' }, theta: { alpha: '0.' } })

    params = withMethodText(params, 'arima', 'p', '')
    expect(params).toEqual({ theta: { alpha: '0.' } })
  })
})

describe('forecast request', () => {
  const settings = { ...DEFAULT_FORECAST_SETTINGS, method: 'arima' }

  it('turns the typed text into numbers, and leaves out what is empty', () => {
    const typed = { ...settings, horizon: '24', ci_alpha: '0.05', paramsByMethod: { arima: { p: '2', alpha: '.5' } } }
    const { body, errors } = forecastRequest(typed, catalog[0].params)
    expect(errors).toEqual({})
    expect(body).toEqual({
      method: 'arima', horizon: 24, lookback: undefined, ci_alpha: 0.05, quantity: 'price',
      params: { p: 2, alpha: 0.5 }, denoise: undefined,
    })
  })

  it('refuses an empty horizon and a parameter that does not fit', () => {
    const typed = { ...settings, horizon: '', paramsByMethod: { arima: { p: 'two' } } }
    expect(Object.keys(forecastRequest(typed, catalog[0].params).errors)).toEqual(['horizon', 'p'])
  })

})

describe('backtest advanced parameter contracts', () => {
  it('offers only metadata fields shared by every selected method', () => {
    expect(sharedBacktestParamDefs(['arima', 'theta'], catalog).map((item) => item.name)).toEqual([
      'alpha',
    ])
    expect(sharedBacktestParamDefs(['arima', 'naive'], catalog)).toEqual([])
  })

  it('filters hidden shared and per-method values from the request', () => {
    expect(
      scopedBacktestParams(
        ['arima', 'theta'],
        catalog,
        { alpha: 0.1, p: 3, stale: true },
        {
          arima: { p: 2, unknown: 'drop' },
          theta: { alpha: 0.3 },
          naive: { stale: true },
        }
      )
    ).toEqual({
      params: { alpha: 0.1 },
      params_per_method: {
        arima: { p: 2 },
        theta: { alpha: 0.3 },
      },
      errors: {},
    })
  })
})

describe('stored forecast settings', () => {
  const opened = { method: 'theta', horizon: 12, lookback: '', quantity: 'price', ci_alpha: 0.1, paramsByMethod: {} }

  it('follow a new default if an earlier version had stored the old one just by opening the panel', () => {
    expect(normalizeForecastSettings(opened)).toEqual(DEFAULT_FORECAST_SETTINGS)
    expect(normalizeForecastSettings({ ...opened, version: 2 }).method).toBe('theta')
  })

  it('keep what an earlier version had stored as a choice', () => {
    expect(normalizeForecastSettings({ ...opened, method: 'arima', horizon: 24, lookback: 300, ci_alpha: 0.2 }))
      .toMatchObject({ method: 'arima', horizon: '24', lookback: '300', ci_alpha: '0.2' })
  })

  it.each([[{ horizon: 0 }], [{ horizon: 'soon' }], [{ ci_alpha: 5 }], [{ paramsByMethod: [1] }], ['text'], [null], [undefined]])(
    'fall back to the defaults for %j', (saved) => expect(normalizeForecastSettings(saved)).toEqual(DEFAULT_FORECAST_SETTINGS)
  )

  it('hold only what differs from the defaults', () => {
    expect(changedForecastSettings(DEFAULT_FORECAST_SETTINGS)).toEqual({ version: 2 })
    const changed = { ...DEFAULT_FORECAST_SETTINGS, method: 'theta', horizon: '24' }
    expect(changedForecastSettings(changed)).toEqual({ version: 2, method: 'theta', horizon: '24' })
    expect(normalizeForecastSettings(changedForecastSettings(changed))).toEqual(changed)
  })
})
