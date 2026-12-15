import { describe, expect, it } from 'vitest'
import type { HistoryBar } from '../types'
import {
  DEFAULT_CHART_INDICATORS,
  SAMPLE_TRADE_INDICATORS,
  barsHaveUsableVolume,
  buildIndicatorOverlays,
  buildIndicatorsQuery,
  expectedIndicatorColumns,
  filteredClosePoints,
  historyOhlcvForIndicators,
  missingIndicatorMessages,
  normalizeChartIndicators,
} from './indicatorSpec'

function bar(partial: Partial<HistoryBar> & { time: number }): HistoryBar {
  return {
    open: 1,
    high: 1.1,
    low: 0.9,
    close: 1.05,
    ...partial,
  }
}

describe('normalizeChartIndicators', () => {
  it('fills missing flags from the all-off default', () => {
    expect(normalizeChartIndicators({ ema20: true })).toEqual({
      ...DEFAULT_CHART_INDICATORS,
      ema20: true,
    })
  })

  it('ignores unknown or non-boolean values', () => {
    expect(normalizeChartIndicators({ ema20: true, rsi14: 'yes' } as never)).toEqual({
      ...DEFAULT_CHART_INDICATORS,
      ema20: true,
    })
  })
})

describe('history query shaping', () => {
  it('builds the sample-trade indicator spec and leaves ohlcv unset', () => {
    expect(buildIndicatorsQuery(SAMPLE_TRADE_INDICATORS)).toBe(
      'EMA(20), EMA(50), RSI(14), MACD(12,26,9)'
    )
    expect(historyOhlcvForIndicators(SAMPLE_TRADE_INDICATORS)).toBeUndefined()
  })

  it('requests ohlcv only when the volume pane is on', () => {
    expect(historyOhlcvForIndicators({ ...DEFAULT_CHART_INDICATORS, volume: true })).toBe('ohlcv')
    expect(buildIndicatorsQuery({ ...DEFAULT_CHART_INDICATORS, volume: true })).toBeUndefined()
  })

  it('returns no spec when every server-side indicator is off', () => {
    expect(buildIndicatorsQuery(DEFAULT_CHART_INDICATORS)).toBeUndefined()
    expect(expectedIndicatorColumns(DEFAULT_CHART_INDICATORS)).toEqual([])
  })
})

describe('missingIndicatorMessages', () => {
  const bars = [bar({ time: 1, rsi_14: 55 })]

  it('reports requested columns that the payload omitted', () => {
    const messages = missingIndicatorMessages(
      { ...DEFAULT_CHART_INDICATORS, ema20: true, rsi14: true },
      ['rsi_14'],
      bars
    )
    expect(messages.some((message) => /EMA 20/i.test(message))).toBe(true)
    expect(messages.some((message) => /RSI 14/i.test(message))).toBe(false)
  })

  it('warns when volume is on but every bar is empty', () => {
    const messages = missingIndicatorMessages(
      { ...DEFAULT_CHART_INDICATORS, volume: true },
      [],
      [bar({ time: 1, tick_volume: 0 })]
    )
    expect(messages.join(' ')).toMatch(/no usable tick volume/i)
  })

  it('stays quiet before bars arrive', () => {
    expect(
      missingIndicatorMessages(SAMPLE_TRADE_INDICATORS, undefined, [])
    ).toEqual([])
  })
})

describe('buildIndicatorOverlays', () => {
  it('uses confirmed filtered columns with the selected suffix for close and indicators', () => {
    const bars = [bar({ time: 1, close_dn: 999, close_ma: 1.2, rsi_14: 55, rsi_14_ma: 52 })]
    const context = {
      spec: { method: 'sma', columns: 'all', suffix: '_ma' },
      status: 'applied', added: ['close', 'rsi_14'],
    }
    const selection = { ...DEFAULT_CHART_INDICATORS, rsi14: true }
    expect(filteredClosePoints(bars, context)).toEqual([{ time: 1, value: 1.2 }])
    expect(buildIndicatorOverlays(bars, selection, context)[0].points[0].value).toBe(52)
    expect(filteredClosePoints(bars, { ...context, status: 'skipped' })).toEqual([])
    expect(filteredClosePoints(bars, { ...context, added: ['rsi_14'] })).toEqual([])
    expect(buildIndicatorOverlays(bars, selection, { ...context, added: ['close'] })[0].points[0].value).toBe(55)
  })

  it('maps EMA to the price pane and RSI to its own pane', () => {
    const overlays = buildIndicatorOverlays(
      [
        bar({ time: 10, ema_20: 1.2, rsi_14: 40 }),
        bar({ time: 20, ema_20: 1.3, rsi_14: 62 }),
      ],
      { ...DEFAULT_CHART_INDICATORS, ema20: true, rsi14: true }
    )
    const ema = overlays.find((overlay) => overlay.name === 'indicator:ema_20')
    const rsi = overlays.find((overlay) => overlay.name === 'indicator:rsi_14')
    expect(ema?.pane).toBe('price')
    expect(ema?.points).toHaveLength(2)
    expect(rsi?.pane).toBe('rsi')
    expect(rsi?.referenceLines?.map((line) => line.price)).toEqual([70, 30])
  })

  it('skips non-finite warmup gaps and colors MACD histogram by sign', () => {
    const overlays = buildIndicatorOverlays(
      [
        bar({ time: 1, macd_12_26_9: Number.NaN }),
        bar({
          time: 2,
          macd_12_26_9: 0.2,
          macd_h_12_26_9: 0.05,
          macd_s_12_26_9: 0.1,
        }),
        bar({
          time: 3,
          macd_12_26_9: -0.1,
          macd_h_12_26_9: -0.02,
          macd_s_12_26_9: 0.0,
        }),
      ],
      { ...DEFAULT_CHART_INDICATORS, macd: true }
    )
    const hist = overlays.find((overlay) => overlay.name === 'indicator:macd_h')
    expect(hist?.kind).toBe('histogram')
    expect(hist?.points.map((point) => point.color)).toEqual(['#22c55e', '#ef4444'])
    expect(overlays.find((overlay) => overlay.name === 'indicator:macd')?.points).toHaveLength(2)
  })

  it('omits the volume series when no bar has usable volume', () => {
    const overlays = buildIndicatorOverlays(
      [bar({ time: 1, tick_volume: 0 })],
      { ...DEFAULT_CHART_INDICATORS, volume: true }
    )
    expect(overlays.find((overlay) => overlay.name === 'indicator:volume')).toBeUndefined()
    expect(barsHaveUsableVolume([bar({ time: 1, tick_volume: 12 })])).toBe(true)
  })

  it('renders a selected post-indicator denoise column and labels it as filtered', () => {
    const overlays = buildIndicatorOverlays(
      [
        bar({ time: 1, rsi_14: 40, rsi_14_dn: 44 }),
        bar({ time: 2, rsi_14: 60, rsi_14_dn: 55 }),
      ],
      { ...DEFAULT_CHART_INDICATORS, rsi14: true },
      {
        spec: { method: 'ema', columns: ['rsi_14'], when: 'post_ti', keep_original: true },
        status: 'applied',
      }
    )
    const rsi = overlays.find((overlay) => overlay.name === 'indicator:rsi_14')
    expect(rsi?.points.map((point) => point.value)).toEqual([44, 55])
    expect(rsi?.label).toBe('RSI 14 · filtered')
  })

  it('resolves prefiltered EMA and MACD outputs using the reported input and suffix', () => {
    const bars = [bar({ time: 1, ema_20_ma: 1.14, macd_12_26_9_ma: 0.1, macd_h_12_26_9_ma: -0.2 })]
    const context = {
      spec: { method: 'sma', columns: 'close', when: 'pre_ti' as const },
      status: 'applied', added: ['close'],
      indicatorInput: 'pre_ti_denoised_ohlcv' as const, indicatorSuffix: '_ma',
    }
    const selection = { ...DEFAULT_CHART_INDICATORS, ema20: true, macd: true, rsi14: true }
    const overlays = buildIndicatorOverlays(bars, selection, context)
    expect(overlays.map(series => series.label)).toEqual(['EMA 20 · filtered', 'MACD hist · filtered', 'MACD · filtered'])
    const messages = missingIndicatorMessages(selection, Object.keys(bars[0]), bars, context)
    expect(messages).toHaveLength(1)
    expect(messages[0]).toContain('RSI 14')
    expect(buildIndicatorOverlays(bars, selection, { ...context, indicatorInput: 'raw_ohlcv' })).toEqual([])
  })

  it('uses raw indicator values when the requested denoise was skipped', () => {
    const overlays = buildIndicatorOverlays(
      [bar({ time: 1, ema_20: 1.2, ema_20_dn: 9.9 })],
      { ...DEFAULT_CHART_INDICATORS, ema20: true },
      {
        spec: { method: 'ema', columns: 'ema_20', keep_original: true },
        status: 'skipped',
      }
    )
    const ema = overlays.find((overlay) => overlay.name === 'indicator:ema_20')
    expect(ema?.points[0].value).toBe(1.2)
    expect(ema?.label).toBe('EMA 20')
  })
})
