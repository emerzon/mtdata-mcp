import { describe, expect, it } from 'vitest'
import {
  buildVolatilityRequest,
  volatilityResultMetrics,
} from './volatilityContracts'

describe('volatility request contracts', () => {
  it('omits proxy for the default direct estimator', () => {
    const request = buildVolatilityRequest({
      symbol: 'EURUSD',
      timeframe: 'H1',
      method: 'adaptive',
      horizon: 12,
      proxy: 'squared_return',
      methodInfo: {
        method: 'adaptive',
        available: true,
        requires: [],
        params: [],
      },
    })

    expect(request).not.toHaveProperty('proxy')
  })

  it.each([
    ['', 'abs_return'],
    ['not_valid', 'abs_return'],
    ['squared_return', 'squared_return'],
  ])('sends a valid proxy for methods that use one (selected: "%s")', (selected, sent) => {
    const request = buildVolatilityRequest({
      symbol: 'EURUSD',
      timeframe: 'H1',
      method: 'theta',
      horizon: 12,
      proxy: selected,
      methodInfo: {
        method: 'theta',
        available: true,
        requires: [],
        params: [],
        valid_proxies: ['squared_return', 'abs_return'],
        default_proxy: 'abs_return',
      },
    })

    expect(request.proxy).toBe(sent)
  })

  it('presents requested-horizon volatility before annualized context', () => {
    const metrics = volatilityResultMetrics({
      symbol: 'EURUSD',
      timeframe: 'H1',
      method: 'ewma',
      horizon: 12,
      expected_move: 0.0249,
      last_price: 1.17452,
      volatility_horizon: 0.021234,
      volatility_annualized: 0.194444,
    }, 5)

    expect(metrics.map(({ label, primary }) => ({ label, primary }))).toEqual([
      { label: '12-bar volatility', primary: true },
      { label: 'Annualized volatility', primary: false },
    ])
    expect(metrics[0].percent).toBeCloseTo(2.1234)
    expect(metrics[1].percent).toBeCloseTo(19.4444)
    expect(metrics.map(({ move }) => move)).toEqual([0.0249, undefined])
  })
})
