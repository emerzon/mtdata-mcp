import {
  CandlestickSeries,
  createChart,
  HistogramSeries,
  IChartApi,
  ISeriesApi,
  LineSeries,
  LineStyle,
  TickMarkType,
  Time,
} from 'lightweight-charts'
import { useEffect, useRef, useState } from 'react'
import { decimalsForSize, priceFormat } from '../lib/decimals'
import { formatSignedPercent } from '../lib/format'
import { barClock, type BarClock } from '../lib/barClock'
import type { HistoryBar, ChartOverlay, PriceLineSpec } from '../types'

export type OHLCChartProps = {
  /** Symbol and timeframe. Another chart opens at its newest bar. */
  chart?: string
  data: HistoryBar[]
  /** Decimals of a price. */
  decimals?: number
  onAnchor?: (t: number) => void
  /** The first bar has come into view. */
  onStartReached?: () => void
  /** Stands at the first bar while it is in view. */
  startNote?: string
  overlays?: ChartOverlay[]
  priceLines?: PriceLineSpec[]
  anchorTime?: number
  clock?: BarClock
}

const UTC_CLOCK = barClock('H1', 'UTC', 'UTC')
const NOTHING: never[] = []

/** The values of one bar in words, since an axis can only be read roughly. */
function BarValues({ data, at, decimals, clock }: {
  data: HistoryBar[]
  /** When the bar under the crosshair opened. Without one, the newest bar counts. */
  at: number | null
  decimals: number
  clock: BarClock
}) {
  const index = at === null ? data.length - 1 : data.findIndex((bar) => Math.floor(bar.time) === Math.floor(at))
  const bar = data[index]
  if (!bar) return null
  const before = data[index - 1]?.close
  const change = before ? (bar.close / before - 1) * 100 : null
  return (
    <div className="pointer-events-none absolute left-3 top-2 z-10 flex flex-wrap gap-x-3 pr-16 text-[11px] text-slate-300">
      <span>{clock.label(bar.time)}</span>
      {(['open', 'high', 'low', 'close'] as const).map((name) => (
        <span key={name}>
          <span className="capitalize text-slate-400">{name}</span> {bar[name].toFixed(decimals)}
        </span>
      ))}
      {change !== null && <span title="Change from the close before">{formatSignedPercent(change, 2)}</span>}
    </div>
  )
}

type Curve = ISeriesApi<'Line'> | ISeriesApi<'Histogram'>

const PANES = ['price', 'rsi', 'macd', 'volume'] as const
const LINE_STYLES = { solid: LineStyle.Solid, dashed: LineStyle.Dashed, dotted: LineStyle.Dotted }

const paneOf = (curve: ChartOverlay) => curve.pane ?? 'price'

/** One axis serves all curves of a pane, so they share a format, too. */
function formatOfPane(pane: (typeof PANES)[number], curves: ChartOverlay[], decimals: number) {
  if (pane === 'price') return priceFormat(decimals)
  if (pane === 'volume') return { type: 'volume' as const }
  const values = curves.filter((curve) => paneOf(curve) === pane).flatMap((curve) => curve.points.map((point) => point.value))
  return priceFormat(decimalsForSize(values))
}

export function OHLCChart({
  chart: chartName = '',
  data,
  decimals = 2,
  onAnchor,
  onStartReached,
  startNote,
  overlays = NOTHING,
  priceLines = NOTHING,
  anchorTime,
  clock = UTC_CLOCK,
}: OHLCChartProps) {
  const [hovered, setHovered] = useState<number | null>(null)
  const [isAtStart, setIsAtStart] = useState(false)
  const [isInPast, setIsInPast] = useState(false)
  const ref = useRef<HTMLDivElement | null>(null)
  const apiRef = useRef<IChartApi | null>(null)
  const candleRef = useRef<ISeriesApi<'Candlestick'> | null>(null)
  const anchorRef = useRef<ISeriesApi<'Candlestick'> | null>(null)
  const curvesRef = useRef(new Map<string, Curve>())
  const panesRef = useRef('')
  const shownRef = useRef('')
  // What the chart calls. It is created once, and these change with every update.
  const latest = useRef({ data, onStartReached, onAnchor })
  useEffect(() => {
    latest.current = { data, onStartReached, onAnchor }
  }, [data, onStartReached, onAnchor])

  useEffect(() => {
    if (!ref.current) return
    const chart = createChart(ref.current, {
      autoSize: true,
      layout: { background: { color: '#0f172a' }, textColor: '#a3b3c7' },
      grid: { vertLines: { color: '#1f2937' }, horzLines: { color: '#1f2937' } },
      crosshair: { mode: 1 },
      rightPriceScale: { borderColor: '#1f2937' },
      timeScale: { borderColor: '#1f2937', timeVisible: true },
    })
    candleRef.current = chart.addSeries(CandlestickSeries, {
      upColor: '#22c55e',
      downColor: '#ef4444',
      borderVisible: false,
      wickUpColor: '#22c55e',
      wickDownColor: '#ef4444',
    })
    // The anchor is a vertical line. It says nothing about prices, so it has no label and leaves the scale alone.
    anchorRef.current = chart.addSeries(CandlestickSeries, {
      upColor: '#facc15',
      wickUpColor: '#facc15',
      borderVisible: false,
      lastValueVisible: false,
      priceLineVisible: false,
      autoscaleInfoProvider: () => null,
    })
    apiRef.current = chart

    chart.subscribeClick(({ time }) => {
      if (time !== undefined) latest.current.onAnchor?.(Number(time))
    })
    chart.subscribeCrosshairMove(({ time }) => setHovered(time === undefined ? null : Number(time)))
    chart.timeScale().subscribeVisibleLogicalRangeChange((range) => {
      const showsFirst = range !== null && range.from < 1 && latest.current.data.length > 0
      setIsAtStart(showsFirst)
      if (showsFirst) latest.current.onStartReached?.()
      setIsInPast(chart.timeScale().scrollPosition() < -1)
    })

    return () => {
      chart.remove()
      apiRef.current = null
      curvesRef.current.clear()
      panesRef.current = ''
      shownRef.current = ''
    }
  }, [])

  useEffect(() => {
    apiRef.current?.applyOptions({
      localization: { timeFormatter: (time: Time) => clock.label(Number(time)) },
      timeScale: { tickMarkFormatter: (time: Time, type: TickMarkType) => clock.tick(Number(time), type) },
    })
  }, [clock])

  useEffect(() => {
    candleRef.current?.applyOptions({ priceFormat: priceFormat(decimals) })
  }, [decimals])

  useEffect(() => {
    const chart = apiRef.current
    candleRef.current?.setData(data.map(({ time, open, high, low, close }) => ({ time: time as Time, open, high, low, close })))
    if (!chart || !data.length || shownRef.current === chartName) return
    // Otherwise the next symbol or timeframe opens as many bars in the past as the one before.
    shownRef.current = chartName
    chart.timeScale().scrollToPosition(0, false)
    chart.priceScale('right').applyOptions({ autoScale: true })
  }, [chartName, data])

  useEffect(() => {
    const [low, high] = data.reduce(([least, most], bar) => [Math.min(least, bar.low), Math.max(most, bar.high)], [Infinity, 0])
    const isShown = anchorTime !== undefined && data.length > 0
    // Without an anchor, a point without prices, which shows nothing. While only the candles have data, the library
    // (5.2.1) confuses its times as soon as another series gets some: the axis went blank, or the chart failed.
    const blank = data.slice(0, 1).map(({ time }) => ({ time: time as Time }))
    anchorRef.current?.setData(isShown ? [{ time: anchorTime as Time, open: low, high, low, close: low }] : blank)
  }, [anchorTime, data])

  useEffect(() => {
    const chart = apiRef.current
    if (!chart) return
    const curves = curvesRef.current
    const drawn = overlays.filter((curve) => curve.points.length > 0)
    const panes = PANES.filter((pane) => pane === 'price' || drawn.some((curve) => paneOf(curve) === pane))
    const hasNewPanes = panes.join() !== panesRef.current
    panesRef.current = panes.join()

    for (const [name, series] of curves) {
      if (!hasNewPanes && drawn.some((curve) => curve.name === name)) continue
      chart.removeSeries(series)
      curves.delete(name)
    }
    if (hasNewPanes) {
      for (let index = chart.panes().length - 1; index > 0; index -= 1) chart.removePane(index)
    }

    for (const curve of drawn) {
      const options = {
        color: curve.color,
        priceFormat: formatOfPane(paneOf(curve), drawn, decimals),
        // The label on the axis has name and value. A line across the chart would look like a price level.
        title: curve.label ?? '',
        lastValueVisible: Boolean(curve.label),
        priceLineVisible: false,
      }
      const known = curves.get(curve.name)
      const place = panes.indexOf(paneOf(curve))
      const series: Curve = known ?? (curve.kind === 'histogram'
        ? chart.addSeries(HistogramSeries, options, place)
        : chart.addSeries(LineSeries, {
            ...options,
            lineWidth: curve.lineWidth ?? 2,
            lineStyle: LINE_STYLES[curve.lineStyle ?? 'solid'],
          }, place))
      if (known) {
        known.applyOptions(options)
      } else {
        curves.set(curve.name, series)
        for (const { price, color, title } of curve.referenceLines ?? []) {
          series.createPriceLine({ price, color, title, lineWidth: 1, lineStyle: LineStyle.Dashed, axisLabelVisible: true })
        }
      }
      series.setData(curve.points.map(({ time, value, color }) => ({ time: time as Time, value, ...(color ? { color } : {}) })))
    }

    // Only now, so that heights which the user has chosen survive the next update.
    if (hasNewPanes && panes.length > 1) {
      chart.panes().forEach((pane, index) => pane.setStretchFactor(index === 0 ? 0.72 : 0.28 / (panes.length - 1)))
    }
  }, [overlays, decimals])

  useEffect(() => {
    const series = candleRef.current
    if (!series) return
    const lines = priceLines.map(({ price, color, title, lineWidth = 1, lineStyle = LineStyle.Dotted }) =>
      series.createPriceLine({ price, color, title, lineWidth, lineStyle, axisLabelVisible: true })
    )
    return () => lines.forEach((line) => series.removePriceLine(line))
  }, [priceLines])

  return (
    <div className="relative h-full w-full">
      <div className="h-full w-full" ref={ref} />
      <BarValues data={data} at={hovered} decimals={decimals} clock={clock} />
      {isAtStart && startNote && (
        <div role="status" className="pointer-events-none absolute bottom-10 left-16 z-10 text-xs text-slate-300">
          {startNote}
        </div>
      )}
      {isInPast && data.length > 0 && (
        <button
          type="button"
          className="btn absolute bottom-10 right-24 z-10 bg-slate-700 hover:bg-slate-600"
          onClick={() => apiRef.current?.timeScale().scrollToRealTime()}
        >
          To the newest bar
        </button>
      )}
    </div>
  )
}
