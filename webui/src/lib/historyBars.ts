import type { HistoryBar } from '../types'

/** Merge windows of candles, sorted by time. If two have the same candle, the later window counts. */
export function mergeHistoryBars(...windows: ReadonlyArray<readonly HistoryBar[]>): HistoryBar[] {
  const byTime = new Map<number, HistoryBar>()
  for (const window of windows) {
    for (const bar of window) {
      if (!Number.isFinite(bar.time)) continue
      // Candle opens are second-granularity. Normalize harmless float transport noise
      // so a live update replaces its base row instead of drawing a duplicate candle.
      byTime.set(Math.round(bar.time), bar)
    }
  }
  return Array.from(byTime.values()).sort((left, right) => left.time - right.time)
}

/**
 * Add an answer to the bars that are known. The answer came later, so its bars replace known ones: a finished bar the
 * unfinished one of an earlier answer. Returns null if bars are missing between the known ones and the answer.
 */
export function joinBars(known: HistoryBar[], answer: HistoryBar[]): HistoryBar[] | null {
  if (known.length && answer.length && answer[0].time > known[known.length - 1].time) return null
  return mergeHistoryBars(known, answer)
}
