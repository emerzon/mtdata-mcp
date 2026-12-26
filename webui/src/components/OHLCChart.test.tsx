// @vitest-environment jsdom
import { act, screen } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { barClock } from '../lib/barClock'
import { answers } from '../test/answers'
import { charts } from '../test/fakeChart'
import { renderPage } from '../test/page'
import type { ChartOverlay } from '../types'
import { OHLCChart, type OHLCChartProps } from './OHLCChart'

vi.mock('lightweight-charts', async () => (await import('../test/fakeChart')).library)

const bars = answers.history.data
const draw = (props: Partial<OHLCChartProps> = {}) => <OHLCChart data={bars} decimals={5} {...props} />
const curve = (name: string, pane: ChartOverlay['pane'], ...values: number[]): ChartOverlay => ({
  name, pane, label: name, color: '#38bdf8', points: values.map((value, index) => ({ time: bars[index].time, value })),
})
const precision = (options: Record<string, unknown>) => (options.priceFormat as { precision: number }).precision

beforeEach(() => { charts.length = 0 })

describe('numbers on the chart', () => {
  it('have the decimals of the symbol, and those of an indicator the ones that its size needs', () => {
    renderPage(draw({ overlays: [curve('EMA 20', 'price', 1.0695), curve('MACD', 'macd', 0.0005, -0.0012), curve('RSI 14', 'rsi', 54.31)] }))
    const chart = charts.at(-1)!
    const shown = [chart.series[0], ...['EMA 20', 'MACD', 'RSI 14'].map((name) => chart.curve(name)!)]
    expect(shown.map((series) => precision(series.options))).toEqual([5, 5, 5, 1])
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
    act(() => chart.showRange({ from: 1.2, to: 50 }))
    expect(onStartReached).not.toHaveBeenCalled()
    act(() => chart.showRange({ from: 0.8, to: 50 }))
    expect(onStartReached).toHaveBeenCalledTimes(1)
    rerender(draw({ onStartReached, startNote: 'Start of the available history' }))
    expect(screen.getByText('Start of the available history')).toBeTruthy()
    act(() => chart.showRange({ from: 5, to: 50 }))
    expect(screen.queryByText('Start of the available history')).toBeNull()
  })
})

describe('times on the chart', () => {
  it('follow the chosen clock, and daily bars the broker', () => {
    const { rerender } = renderPage(draw({ clock: barClock('H1', 'UTC', 'Europe/Athens') }))
    const chart = charts.at(-1)!
    const crosshair = () => (chart.options.localization as { timeFormatter: (time: number) => string }).timeFormatter
    const monday = Date.parse('2026-12-20T22:00:00Z') / 1000
    expect(crosshair()(monday)).toBe('Sun, 20 Dec 2026, 22:00')
    rerender(draw({ clock: barClock('D1', 'UTC', 'Europe/Athens') }))
    expect(crosshair()(monday)).toBe('Mon, 21 Dec 2026')
    expect(screen.getByText(barClock('D1', 'UTC', 'Europe/Athens').label(bars.at(-1)!.time))).toBeTruthy()
  })
})

describe('curves on the chart', () => {
  const [ema, rsi] = [curve('EMA 20', 'price', 1.0695, 1.07), curve('RSI 14', 'rsi', 54.31, 55)]

  it('have their name and value once at the axis, and no line across the chart', () => {
    const forecast: ChartOverlay = { ...ema, name: 'forecast', label: undefined }
    renderPage(draw({ overlays: [ema, forecast] }))
    const [, , labelled, unlabelled] = charts.at(-1)!.series
    expect(labelled.options).toMatchObject({ title: 'EMA 20', lastValueVisible: true, priceLineVisible: false })
    expect(unlabelled.options).toMatchObject({ title: '', lastValueVisible: false, priceLineVisible: false })
    expect([...labelled.lines, ...unlabelled.lines]).toEqual([])
  })

  it('stay in place during updates, with the heights that the user has given to the panes', () => {
    const { rerender } = renderPage(draw({ overlays: [ema, rsi] }))
    const chart = charts.at(-1)!
    const before = chart.curve('RSI 14')!
    expect(chart.stretch).toEqual([0.72, 0.28])
    chart.stretch = [0.5, 0.5]
    rerender(draw({ overlays: [ema, curve('RSI 14', 'rsi', 54.31, 60)] }))
    expect(chart.curve('RSI 14')).toBe(before)
    expect(before.data.at(-1)).toEqual({ time: bars[1].time, value: 60 })
    expect(chart.stretch).toEqual([0.5, 0.5])
  })

  it('go when they are switched off, together with their pane', () => {
    const { rerender } = renderPage(draw({ overlays: [ema, rsi, curve('MACD', 'macd', 0.001)] }))
    const chart = charts.at(-1)!
    expect(chart.curve('MACD')!.pane).toBe(2)
    rerender(draw({ overlays: [ema, curve('MACD', 'macd', 0.001)] }))
    expect(chart.curve('RSI 14')).toBeUndefined()
    expect(chart.curve('MACD')!.pane).toBe(1)
    expect(chart.stretch).toHaveLength(2)
  })
})

describe('the anchor', () => {
  it('is a line through its bar that neither changes the scale nor looks like a price', () => {
    const { rerender } = renderPage(draw({ anchorTime: bars[7].time }))
    const marker = charts.at(-1)!.series[1]
    expect(marker.data).toMatchObject([
      { time: bars[7].time, low: Math.min(...bars.map((bar) => bar.low)), high: Math.max(...bars.map((bar) => bar.high)) },
    ])
    expect((marker.options.autoscaleInfoProvider as () => unknown)()).toBeNull()
    expect(marker.options).toMatchObject({ lastValueVisible: false, priceLineVisible: false })
    rerender(draw())
    expect(marker.data).toEqual([{ time: bars[0].time }]) // no prices, so nothing is drawn
  })

  it('leaves the candles never alone, or the library would lose the time axis with the next update', () => {
    const { rerender } = renderPage(draw({ data: [] }))
    const [candles, marker] = charts.at(-1)!.series
    for (const data of [bars, [...bars], bars.slice(0, 2)]) {
      rerender(draw({ data }))
      expect([candles.data.length, marker.data.length]).toEqual([data.length, 1])
    }
    rerender(draw({ data: [] }))
    expect([candles.data, marker.data]).toEqual([[], []])
  })
})

describe('another symbol or timeframe', () => {
  it('opens at its newest bar, and updates leave the view alone', () => {
    const { rerender } = renderPage(draw({ chart: 'EURUSD H1' }))
    const chart = charts.at(-1)!
    act(() => chart.scroll(-300))
    rerender(draw({ chart: 'EURUSD H1', data: [...bars] }))
    expect(chart.position).toBe(-300)
    rerender(draw({ chart: 'EURUSD D1', data: [] })) // still loading
    chart.autoScale = false
    rerender(draw({ chart: 'EURUSD D1', data: bars.slice(5) }))
    expect([chart.position, chart.autoScale]).toEqual([0, true])
  })

  it('is one click away from the newest bar after scrolling back', async () => {
    const { user } = renderPage(draw())
    const chart = charts.at(-1)!
    expect(screen.queryByRole('button', { name: 'To the newest bar' })).toBeNull()
    act(() => chart.scroll(-300))
    await user.click(screen.getByRole('button', { name: 'To the newest bar' }))
    expect(chart.position).toBe(0)
  })
})
