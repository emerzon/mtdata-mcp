import { describe, expect, it } from 'vitest'
import { answers } from '../test/answers'
import { decimalsForSize, priceDecimals, priceFormat } from './decimals'

describe('decimals on the chart', () => {
  it('takes those of the broker, also if no loaded price needs them all', () => {
    const { data, price_precision } = answers.history
    expect(priceDecimals(price_precision, data.map((bar) => bar.close))).toBe(5)
    expect(priceDecimals(2, [7348.1])).toBe(2)
  })

  it.each([
    [[1.0695, 1.06953], 5], [[161.64, 161.643], 3], [[44869.58], 2], [[7348], 0], [[1.0695300000000001], 5], [[0.0000012], 7], [[], 0],
  ])('counts them in the prices %j otherwise', (closes, decimals) => expect(priceDecimals(undefined, closes)).toBe(decimals))

  it.each([
    [[-0.00052, 0.0001], 6], [[0.0012], 5], [[54.3, 12], 1], [[152, -3], 0], [[1.25], 2], [[0], 2], [[], 2],
  ])('shows an indicator with the size of %j', (values, decimals) => expect(decimalsForSize(values)).toBe(decimals))

  it('moves the axis in steps of the last decimal', () => {
    expect(priceFormat(5)).toEqual({ type: 'price', precision: 5, minMove: 0.00001 })
    expect(priceFormat(0)).toEqual({ type: 'price', precision: 0, minMove: 1 })
  })
})
