import { describe, expect, it } from 'vitest'
import { readBoolean, readText, readValues, valueText } from './typedText'

const read = (text: string, type: string) => readText(text, { type }).value

describe('reading what was typed', () => {
  it.each([
    ['0.05', 'float|null', 0.05], ['.5', 'float', 0.5], ['1e-3', 'number', 0.001], ['-2.', 'number', -2],
    ['24', 'int', 24], ['24', 'int|null', 24], ['0.5', 'int|float', 0.5], ['none', 'str|null', null],
    ['yes', 'bool', true], ['off', 'boolean', false],
    ['1, 2, 24', 'list', [1, 2, 24]], ['[1, 2, 24]', 'Tuple', [1, 2, 24]], ['naive, theta', 'list[str]', ['naive', 'theta']],
    ['{"theta": {"seasonality": 24}}', 'dict', { theta: { seasonality: 24 } }],
    ['[0.1, 0.3]', 'number_or_pair', [0.1, 0.3]], ['0.95', 'integer_or_fraction', 0.95], ['auto', 'number_or_auto', 'auto'],
    ['0.5', 'Union', 0.5], ['true', 'Union', true], ['null', 'Union', null], ['adaptive', 'Union', 'adaptive'],
    ['EURUSD, USDJPY', 'string | list[string]', 'EURUSD, USDJPY'], ['["a", "b"]', 'string | list[string]', ['a', 'b']],
    ['2 hours', 'string | number', '2 hours'], ['1797948000', 'string | number', 1797948000],
  ])('reads %s as %s', (text, type, value) => {
    expect(readText(text, { type })).toEqual({ value })
    if (value !== null) expect(read(valueText(value), type)).toEqual(value)
  })

  it.each([
    ['abc', 'float|null'], ['0,05', 'float'], ['2.5', 'int'], ['1e999', 'number'], ['maybe', 'bool'],
    ['[1, 2', 'list'], ['alpha=1', 'dict'], ['[1, 2, 3]', 'number_or_pair'],
  ])('says what is wrong with %s as %s', (text, type) => {
    const { value, error } = readText(text, { type })
    expect(value).toBeUndefined()
    expect(error).toMatch(/^Enter /)
  })

  it('checks limits, choices and required fields', () => {
    const horizon = { type: 'integer', required: true, minimum: 1, maximum: 500 }
    expect(readText('', horizon).error).toBe('Required.')
    expect(readText('0', horizon).error).toBe('At least 1.')
    expect(readText('501', horizon).error).toBe('At most 500.')
    const confidence = { type: 'number', exclusiveMinimum: 0.5, exclusiveMaximum: 1 }
    expect(readText('0.5', confidence).error).toBe('More than 0.5.')
    expect(readText('1', confidence).error).toBe('Less than 1.')
    expect(readText('0.95', confidence)).toEqual({ value: 0.95 })
    expect(readText('mid', { type: 'string', choices: ['low', 'high'] }).error).toBe('Choose one of the values.')
    expect(readText('', { type: 'integer' })).toEqual({})
  })

  it('keeps integers that JavaScript would round as text', () => {
    expect(read('9007199254740991', 'integer')).toBe(9007199254740991)
    expect(read('9007199254740993', 'integer')).toBe('9007199254740993')
    expect(read('9007199254740993', 'Union')).toBe('9007199254740993')
    expect(readText('18446744073709551615', { type: 'int', minimum: 0, maximum: 18446744073709551615 }).value)
      .toBe('18446744073709551615')
    expect(readText('2.0000000000000001', { type: 'integer' }).error).toBeTruthy()
  })

  it.each([
    ['true', true], ['1', true], [' YES ', true], ['On', true], [true, true],
    ['false', false], ['0', false], [' NO ', false], ['Off', false], ['maybe', undefined], [null, undefined],
  ])('knows the words for yes and no: %s', (value, expected) => expect(readBoolean(value)).toBe(expected))
})

describe('reading a form', () => {
  const definitions = [
    { name: 'btype', type: 'string', choices: ['low', 'bandpass'] },
    { name: 'cutoff', type: 'number_or_pair' },
    { name: 'tol', type: 'number' },
    { name: 'drop', type: 'array' },
    { name: 'period', type: 'integer', required: true, minimum: 2 },
  ]

  it('leaves empty fields out, and keeps an explicit null and names without a definition', () => {
    const draft = { btype: '', cutoff: '[0.15, 0.3]', tol: '1e-8', drop: null, period: '12', other: 'x' }
    const form = readValues(draft, definitions)
    expect(form).toEqual({ values: { cutoff: [0.15, 0.3], tol: 1e-8, drop: null, period: 12, other: 'x' }, errors: {} })
    expect(readValues(form.values, definitions)).toEqual(form)
  })

  it('names each field that has to be corrected', () => {
    expect(readValues({ tol: 'small' }, definitions).errors)
      .toEqual({ tol: 'Enter a number, such as 0.5.', period: 'Required.' })
  })
})
