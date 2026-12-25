import type { OHLCChartProps } from '../OHLCChart'

/** Stands in for the chart, which draws on a canvas: shows as text what the page hands over. */
export function OHLCChart({ data, overlays = [], priceLines = [], onAnchor }: OHLCChartProps) {
  return (
    <div>
      <output aria-label="bars">{data.length}</output>
      <ul aria-label="curves">
        {overlays.map((curve) => <li key={curve.name}>{curve.name}</li>)}
      </ul>
      <ul aria-label="price lines">
        {priceLines.map((line) => <li key={`${line.title} ${line.price}`}>{line.title}</li>)}
      </ul>
      <button onClick={() => onAnchor?.(data[data.length - 13].time)}>click a candle</button>
    </div>
  )
}
