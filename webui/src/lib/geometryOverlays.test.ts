import { describe, expect, it } from 'vitest'
import { LineStyle } from 'lightweight-charts'
import {
  confluencePriceLines,
  exposurePriceLines,
  ideaPlans,
  ideaPriceLines,
  pivotPriceLines,
  supportResistancePriceLines,
  volumeProfilePriceLines,
} from './geometryOverlays'

describe('geometryOverlays', () => {
  it('maps pivot and support/resistance levels to native price lines', () => {
    const pivots = pivotPriceLines([
      { level: 'R1', value: 1.2 },
      { level: 'PP', value: 1.1 },
    ])
    expect(pivots).toEqual([
      expect.objectContaining({ title: 'R1', lineStyle: LineStyle.Dashed, lineWidth: 1 }),
      expect.objectContaining({ title: 'PP', color: '#facc15' }),
    ])
    const sr = supportResistancePriceLines([
      { type: 'resistance', value: 1.25, touches: 3 },
      { type: 'support', value: 1.05, touches: 2 },
    ])
    expect(sr.map((row) => row.title)).toEqual(['Res (3)', 'Sup (2)'])
    expect(sr[0].lineStyle).toBe(LineStyle.Dotted)
  })

  it('maps confluence types to colored lines', () => {
    const lines = confluencePriceLines([
      { price: 1.1, role: 'below' },
      { price: 1.2, role: 'above' },
      { price: 1.15, role: 'inside' },
    ])
    expect(lines.map((row) => row.title)).toEqual(['Conf support', 'Conf resistance', 'Conf inside'])
    expect(lines[1].color).toBe('#fb7185')
  })

  it('maps volume profile poc/vah/val', () => {
    const lines = volumeProfilePriceLines({ poc: 1.1, vah: 1.12, val: 1.08, profile_source: 'ticks' })
    expect(lines.map((row) => row.title)).toEqual(['POC', 'VAH', 'VAL'])
  })

  it('says which volume profiles are estimates', () => {
    const lines = volumeProfilePriceLines({ poc: 1.1, vah: 1.12, val: 1.08, profile_source: 'm1_bars' })
    expect(lines.map((row) => row.title)).toEqual([
      'POC (from M1 bars)',
      'VAH (from M1 bars)',
      'VAL (from M1 bars)',
    ])
  })

  it('draws the levels of an order that is ready', () => {
    const order = { symbol: 'EURUSD', order_type: 'BUY' as const, volume: 0.1, stop_loss: 1.09, take_profit: 1.11 }
    const lines = ideaPriceLines(ideaPlans({ direction: 'long', entry: 1.1, order }))
    expect(lines.map((row) => [row.title, row.price])).toEqual([
      ['Idea entry', 1.1],
      ['Idea TP', 1.11],
      ['Idea SL', 1.09],
    ])
  })

  it('draws both sides if none was chosen', () => {
    const plans = [
      { direction: 'long', entry: 1.1001, stop_loss: 1.09, take_profit: 1.11 },
      { direction: 'short', entry: 1.1, stop_loss: 1.11, take_profit: 1.09 },
    ]
    const titles = ideaPriceLines(ideaPlans({ plans })).map((row) => row.title)
    expect(titles).toEqual([
      'Idea long entry', 'Idea long TP', 'Idea long SL', 'Idea short entry', 'Idea short TP', 'Idea short SL',
    ])
  })

  it('draws nothing for an idea without prices', () => {
    expect(ideaPriceLines(ideaPlans({ decision: 'Stand down: the market is closed.' }))).toEqual([])
    expect(ideaPriceLines(ideaPlans({ entry: 1.1, stop_loss: 0 })).map((row) => row.title)).toEqual(['Idea entry'])
    expect(ideaPlans(null)).toEqual([])
  })

  it('maps read-only exposure without inventing prices', () => {
    const lines = exposurePriceLines(
      [{ ticket: 11, price: 1.1, sl: 1.09, tp: 1.12 }],
      [{ ticket: 22, price: 1.08 }]
    )
    expect(lines).toHaveLength(4)
    expect(lines.some((row) => row.title === 'Pend 22')).toBe(true)
  })

  it('draws both prices of a stop-limit order', () => {
    const lines = exposurePriceLines([], [{ ticket: 22, price: 1.08, stop_limit_price: 1.079 }])
    expect(lines.map((row) => [row.title, row.price])).toEqual([
      ['Pend 22', 1.08],
      ['Pend limit 22', 1.079],
    ])
  })

  it('uses exact ticket strings for unsafe JSON identifiers', () => {
    const unsafeTicket = '9007199254740993'
    const lines = exposurePriceLines(
      [{ ticket: 9007199254740992, ticket_exact: unsafeTicket, price: 1.1 }],
      [{ ticket: 9007199254740992, ticket_exact: unsafeTicket, price: 1.08 }]
    )

    expect(lines.map((row) => row.title)).toEqual([
      `Pos ${unsafeTicket}`,
      `Pend ${unsafeTicket}`,
    ])
  })
})
