// @vitest-environment jsdom
import { act, screen } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { answers } from '../test/answers'
import { charts, library } from '../test/fakeChart'
import { renderPage } from '../test/page'
import type { ChartOverlay } from '../types'
import { OHLCChart, type OHLCChartProps } from './OHLCChart'

vi.mock('lightweight-charts', () => library)

const bars = answers.history.data
const draw = (props: Partial<OHLCChartProps> = {}) => <OHLCChart data={bars} decimals={5} timeZone="UTC" {...props} />
const curve = (name: string, pane: ChartOverlay['pane'], ...values: number[]): ChartOverlay => ({
  name, pane, label: name, points: values.map((value, index) => ({ time: bars[index].time, value })),
})
const precision = (options: Record<string, unknown>) => (options.priceFormat as { precision: number }).precision

beforeEach(() => { charts.length = 0 })

describe('numbers on the chart', () => {
  it('have the decimals of the symbol, and those of an indicator the ones that its size needs', () => {
    renderPage(draw({ overlays: [curve('EMA 20', 'price', 1.0695), curve('MACD', 'macd', 0.0005, -0.0012), curve('RSI 14', 'rsi', 54.31)] }))
    const [candles, ema, macd, rsi] = charts.at(-1)!.series
    expect(candles.kind).toBe('candles')
    expect([candles, ema, macd, rsi].map((series) => precision(series.options))).toEqual([5, 5, 5, 1])
  })

  it('follow the next symbol', () => {
    const { rerender } = renderPage(draw())
    rerender(draw({ decimals: 2 }))
    expect(precision(charts.at(-1)!.series[0].options)).toBe(2)
  })

  it('stand beside the newest bar, and beside the one under the crosshair', () => {
    renderPage(draw())
    const chart = charts.at(-1)!
    const [first, second] = bars
    expect(screen.getByText('close').parentElement!.textContent).toBe(`close ${bars.at(-1)!.close.toFixed(5)}`)
    act(() => chart.crosshair({ time: second.time }))
    expect(screen.getByText('close').parentElement!.textContent).toBe(`close ${second.close.toFixed(5)}`)
    const change = ((second.close / first.close - 1) * 100).toFixed(2)
    expect(screen.getByTitle('Change from the close before').textContent).toContain(`${change}%`)
    act(() => chart.crosshair({}))
    expect(screen.getByText('high').parentElement!.textContent).toBe(`high ${bars.at(-1)!.high.toFixed(5)}`)
  })
})

describe('the first bar on the chart', () => {
  it('asks for older ones when it comes into view, and says if there are none', () => {
    const onStartReached = vi.fn()
    const { rerender } = renderPage(draw({ onStartReached }))
    const chart = charts.at(-1)!
    act(() => chart.showRange({ from: bars[5].time, to: bars[50].time }))
    expect(onStartReached).not.toHaveBeenCalled()
    act(() => chart.showRange({ from: bars[0].time, to: bars[50].time }))
    expect(onStartReached).toHaveBeenCalledTimes(1)
    rerender(draw({ onStartReached, startNote: 'Start of the available history' }))
    expect(screen.getByText('Start of the available history')).toBeTruthy()
    act(() => chart.showRange({ from: bars[5].time, to: bars[50].time }))
    expect(screen.queryByText('Start of the available history')).toBeNull()
  })
})
