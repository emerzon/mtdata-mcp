/** Stands in for lightweight-charts, which needs a canvas: keeps what the page draws, and does not draw it. */

import { vi } from 'vitest'

type Options = Record<string, unknown>
type Handler = (event: { time?: number }) => void

export class FakeSeries {
  data: Array<Record<string, unknown>> = []
  lines: Options[] = []
  constructor(readonly kind: string, readonly options: Options, readonly pane: number) {}
  setData = vi.fn((data: Array<Record<string, unknown>>) => { this.data = data })
  applyOptions = (options: Options) => { Object.assign(this.options, options) }
  createPriceLine = (line: Options) => { this.lines.push(line); return line }
  removePriceLine = (line: Options) => { this.lines = this.lines.filter((other) => other !== line) }
}

export class FakeChart {
  series: FakeSeries[] = []
  options: Options = {}
  click: Handler = () => {}
  crosshair: Handler = () => {}
  /** Reports which times are in view. */
  showRange: (range: { from: number; to: number } | null) => void = () => {}
  stretch = [1]
  /** The distance of the newest bar from the right edge, in bars. Negative after scrolling back. */
  position = 0
  scrolled: Array<() => void> = []

  addSeries = (kind: string, options: Options, pane = 0) => {
    const series = new FakeSeries(kind, { ...options }, pane)
    this.series.push(series)
    while (this.stretch.length <= pane) this.stretch.push(1)
    return series
  }
  removeSeries = (series: FakeSeries) => { this.series = this.series.filter((other) => other !== series) }
  applyOptions = (options: Options) => { Object.assign(this.options, options) }
  panes = () => this.stretch.map((_, index) => ({
    getSeries: () => this.series.filter((series) => series.pane === index),
    setStretchFactor: (factor: number) => { this.stretch[index] = factor },
  }))
  removePane = (index: number) => { this.stretch.splice(index, 1) }
  subscribeClick = (handler: Handler) => { this.click = handler }
  subscribeCrosshairMove = (handler: Handler) => { this.crosshair = handler }
  remove = () => {}
  timeScale = () => ({
    subscribeVisibleTimeRangeChange: (handler: FakeChart['showRange']) => { this.showRange = handler },
    subscribeVisibleLogicalRangeChange: (handler: () => void) => { this.scrolled.push(handler) },
    scrollPosition: () => this.position,
    scrollToPosition: (position: number) => { this.position = position },
    scrollToRealTime: () => { this.position = 0 },
  })
  autoScale = false
  priceScale = () => ({ applyOptions: (options: { autoScale: boolean }) => { this.autoScale = options.autoScale } })
  /** Move the newest bar this many bars away from the right edge. */
  scroll = (position: number) => {
    this.position = position
    this.scrolled.forEach((handler) => handler())
  }
  curve = (name: string) => this.series.find((series) => series.options.title === name)
}

/** The charts of this test, the latest one last. */
export const charts: FakeChart[] = []

export const library = {
  CandlestickSeries: 'candles',
  LineSeries: 'line',
  HistogramSeries: 'histogram',
  LineStyle: { Solid: 0, Dotted: 1, Dashed: 2, LargeDashed: 3, SparseDotted: 4 },
  TickMarkType: { Year: 0, Month: 1, DayOfMonth: 2, Time: 3, TimeWithSeconds: 4 },
  createChart: (_element: unknown, options: Options) => {
    const chart = new FakeChart()
    chart.options = options
    charts.push(chart)
    return chart
  },
}
