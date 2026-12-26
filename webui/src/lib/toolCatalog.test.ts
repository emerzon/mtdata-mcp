import { describe, expect, it } from 'vitest'
import { answers } from '../test/answers'
import { filterToolCatalog, toolFields, toolPresets, uniqueCategories, type ToolCatalogEntry } from './toolCatalog'
import { readText } from './typedText'

const TOOLS: ToolCatalogEntry[] = [
  { name: 'trade_place', category: 'trading', description: 'Place an order' },
  { name: 'forecast_generate', category: 'forecast', description: 'Forecast prices' },
  { name: 'forecast_train', category: 'forecast', description: 'Train a model' },
]

const names = (tools: ToolCatalogEntry[]) => tools.map((tool) => tool.name)

describe('the list of tools', () => {
  it('is searched by name, description and category', () => {
    expect(names(filterToolCatalog(TOOLS, { search: 'ORDER' }))).toEqual(['trade_place'])
    expect(names(filterToolCatalog(TOOLS, { category: 'forecast', search: 'train' }))).toEqual(['forecast_train'])
    expect(uniqueCategories(TOOLS)).toEqual(['forecast', 'trading'])
  })
})

const fieldsOf = (tool: keyof typeof answers.tool_details) => toolFields(answers.tool_details[tool].tool.input_schema)
const field = (tool: keyof typeof answers.tool_details, name: string) => fieldsOf(tool).find((item) => item.name === name)!

describe('the fields of a tool', () => {
  it('have choices, also if the schema refers to them or splits them up', () => {
    expect(field('trade_place', 'order_type')).toMatchObject({ required: true, choices: expect.arrayContaining(['BUY', 'SELL_STOP']) })
    expect(field('forecast_generate', 'quantity')).toMatchObject({ default: 'price', choices: ['price', 'return', 'volatility'] })
    expect(field('support_resistance_levels', 'timeframe').choices).toEqual(expect.arrayContaining(['M1', 'MN1', 'auto']))
  })

  it('have the limits of the schema', () => {
    expect(readText('0', field('trade_place', 'volume')).error).toBe('More than 0.')
    expect(readText('0', field('forecast_generate', 'horizon')).error).toBe('At least 1.')
    expect(readText('1.5', field('forecast_generate', 'horizon')).error).toBe('Enter a whole number.')
  })

  it('take what the schema allows in more than one form', () => {
    const denoise = field('forecast_generate', 'denoise') // a name or an object
    expect(readText('ema', denoise).value).toBe('ema')
    expect(readText('{"method": "ema"}', denoise).value).toEqual({ method: 'ema' })
    const output = field('trade_place', 'output_fields') // a text or a list
    expect(readText('ticket, price', output).value).toBe('ticket, price')
    expect(readText('["ticket"]', output).value).toEqual(['ticket'])
    expect(readText('2 hours', field('trade_place', 'expiration')).value).toBe('2 hours')
    expect(readText('alpha=1', field('forecast_generate', 'params')).error).toMatch(/^Enter a JSON object/)
  })
})

describe('what a form starts with', () => {
  const chart = { symbol: 'USDJPY', timeframe: 'M15' }

  it('is the chart, except for a timeframe that a tool prefers', () => {
    expect(toolPresets(fieldsOf('support_resistance_levels'), chart)).toEqual(chart)
    expect(toolPresets(fieldsOf('forecast_generate'), chart)).toEqual(chart)
    expect(toolPresets(fieldsOf('pivot_compute_points'), chart)).toEqual({ symbol: 'USDJPY' })
  })

  it('is always a preview for whatever trades', () => {
    expect(toolPresets(fieldsOf('trade_place'), chart)).toEqual({ symbol: 'USDJPY', dry_run: 'true' })
  })
})
