/** How many decimals the numbers on the chart need. */

function decimalsOf(value: number): number {
  return value.toFixed(10).replace(/\.?0+$/, '').split('.')[1]?.length ?? 0
}

/** Decimals of a price: what the broker says, or else the most that the loaded closes have. */
export function priceDecimals(fromServer: number | undefined, closes: number[]): number {
  return fromServer ?? closes.reduce((most, close) => Math.max(most, decimalsOf(close)), 0)
}

/** Decimals that show the largest value with three digits: 0.00052, 1.25, 152. */
export function decimalsForSize(values: number[]): number {
  const largest = values.reduce((most, value) => Math.max(most, Math.abs(value)), 0)
  return largest > 0 ? Math.max(0, 2 - Math.floor(Math.log10(largest))) : 2
}

/** The number format of a curve on the chart. */
export function priceFormat(decimals: number) {
  return { type: 'price' as const, precision: decimals, minMove: 10 ** -decimals }
}
