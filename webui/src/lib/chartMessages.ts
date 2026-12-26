import type { OutputWarningLike } from '../types'
import { outputWarningMessage } from './compactForecast'

type Answer = { warnings?: OutputWarningLike[] } | undefined

/** What any chart has now and then, and nobody can change. Indicators, for example, start later than the history. */
const ROUTINE = [
  'forming_candle_included', 'indicators_include_forming_bar', 'indicator_values_missing', 'missing_bars', 'data_delayed',
]
const CLOSED = 'market_closed'
const STALE = 'data_stale'

const codeOf = (warning: OutputWarningLike) => (typeof warning === 'string' ? '' : warning.code ?? '')

/** The time that the first of the answers with this warning names, in epoch seconds. */
function since(code: string, answers: Answer[]): number | undefined {
  for (const warning of answers.flatMap((answer) => answer?.warnings ?? [])) {
    if (typeof warning !== 'string' && warning.code === code && typeof warning.data_as_of === 'string') {
      return Date.parse(warning.data_as_of) / 1000
    }
  }
  return undefined
}

type Answers = { window: Answer; live?: Answer; quote?: Answer }

/**
 * Why no new prices come, in one line that stays the same until they do. The words of the server count the seconds.
 * The quote knows best since when.
 */
export function pauseNote({ window, live, quote }: Answers, moment: (epochSeconds: number) => string): string | undefined {
  const closed = since(CLOSED, [quote, live, window])
  if (closed !== undefined) return `Market closed since ${moment(closed)}.`
  const stale = since(STALE, [quote])
  return stale === undefined ? undefined : `No new quote since ${moment(stale)}.`
}

/** Warnings that the user can do something about, each once. Pauses stand in their own note. */
export function chartWarnings({ window, live, quote, others = [] }: Answers & { others?: Answer[] }): string[] {
  const quoteIsOld = [CLOSED, STALE, 'data_delayed'].some((code) => since(code, [quote]) !== undefined)
  const ignored = [...ROUTINE, CLOSED, ...(quoteIsOld ? [STALE] : [])]
  const warnings = [
    // How old the newest bar is, the latest answer knows best.
    ...(window?.warnings ?? []).filter((warning) => !live || codeOf(warning) !== STALE),
    ...[live, quote, ...others].flatMap((answer) => answer?.warnings ?? []),
  ].filter((warning) => !ignored.includes(codeOf(warning)))
  return [...new Set(warnings.map(outputWarningMessage))]
}

/** Gaps in the bars, such as holidays, for whoever looks for them. */
export function barNotes(window: Answer): string {
  return (window?.warnings ?? []).filter((warning) => codeOf(warning) === 'missing_bars').map(outputWarningMessage).join(' ')
}
