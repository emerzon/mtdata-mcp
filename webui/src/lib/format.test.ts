import { describe, expect, it } from 'vitest'
import { direction, formatMoment, formatMoney, formatSignedPercent, inWords } from './format'

describe('numbers as people read them', () => {
  it.each([
    [0.3057, '+0.31%', 1], [-3.2231, '-3.22%', -1], [-0.0012, '0.00%', 0], [0.004, '0.00%', 0], [0, '0.00%', 0],
    [undefined, '—', 0], [null, '—', 0],
  ])('writes a change of %s as %s', (value, text, sign) => {
    expect(formatSignedPercent(value)).toBe(text)
    expect(direction(value) + 0).toBe(sign)
  })

  it('writes money without the noise of floating point numbers', () => {
    expect(formatMoney(10012.340000000002, 'USD').replace(/\s/, ' ')).toBe('USD 10,012.34')
    expect(formatMoney(1_000_000, 'JPY').replace(/\s/, ' ')).toBe('JPY 1,000,000')
    expect(formatMoney(5, 'USDT')).toBe('USDT 5.00')
    expect(formatMoney(5)).toBe('5.00')
  })

  it('names the day of a result, which can be from yesterday', () => {
    expect(formatMoment(new Date(2026, 11, 22, 14, 5, 59).getTime())).toBe('Tue 14:05')
  })

  it('turns code words into words', () => expect(inWords('closed_outside_regular_session')).toBe('closed outside regular session'))
})
