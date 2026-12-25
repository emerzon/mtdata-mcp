import type { OutputWarningLike } from '../types'
import { outputWarningMessage } from './compactForecast'

type Answer = { warnings?: OutputWarningLike[] } | undefined

/** What any chart has now and then, and nobody can change. */
const ROUTINE = ['forming_candle_included', 'indicators_include_forming_bar', 'missing_bars']
const MARKET_CLOSED = 'market_closed'
/** How old the newest bar is. The latest answer knows best. */
const FRESHNESS = ['data_stale', MARKET_CLOSED]

const codeOf = (warning: OutputWarningLike) => (typeof warning === 'string' ? '' : warning.code ?? '')

/** Warnings that the user can do something about, each once. */
export function chartWarnings({ window, live, others = [] }: { window: Answer; live?: Answer; others?: Answer[] }): string[] {
  const newest = live ?? window
  const warnings = [
    ...(window?.warnings ?? []).filter((warning) => window === newest || !FRESHNESS.includes(codeOf(warning))),
    ...(live?.warnings ?? []),
    ...others.flatMap((answer) => answer?.warnings ?? []),
  ].filter((warning) => ![...ROUTINE, MARKET_CLOSED].includes(codeOf(warning)))
  return [...new Set(warnings.map(outputWarningMessage))]
}

/** Gaps in the bars, such as holidays, for whoever looks for them. */
export function barNotes(window: Answer): string {
  return (window?.warnings ?? []).filter((warning) => codeOf(warning) === 'missing_bars').map(outputWarningMessage).join(' ')
}

/** When the market closed, in epoch seconds. The quote knows it to the second. */
export function closedSince(...answers: Answer[]): number | undefined {
  for (const warning of answers.flatMap((answer) => answer?.warnings ?? [])) {
    if (typeof warning !== 'string' && warning.code === MARKET_CLOSED && typeof warning.data_as_of === 'string') {
      return Date.parse(warning.data_as_of) / 1000
    }
  }
  return undefined
}
