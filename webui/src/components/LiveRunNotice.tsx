import type { LiveOutcome } from '../api/client'
import type { LiveRequest, LiveRun } from '../hooks/useLiveRun'
import { formatToolResult } from '../lib/toolCatalog'

const HEADINGS: Record<LiveOutcome['kind'], string> = {
  done: 'Done',
  check: 'Look at this now',
  refused: 'Refused. Nothing was carried out',
  unclear: 'It may have been carried out',
}

const COLORS: Record<LiveOutcome['kind'], string> = {
  done: 'border-emerald-700 bg-emerald-950 text-emerald-100',
  check: 'border-amber-600 bg-amber-950 text-amber-100',
  refused: 'border-slate-600 bg-slate-900 text-slate-100',
  unclear: 'border-rose-600 bg-rose-950 text-rose-100',
}

function inShort({ tool, args }: LiveRequest): string {
  return [tool, args.symbol, args.order_type, args.volume, args.ticket].filter(Boolean).join(' ')
}

/** What became of the last request that trades. It stays on the page until the user has seen it. */
export function LiveRunNotice({ run }: { run: LiveRun }) {
  const { request, outcome } = run
  if (!request) return null
  if (!outcome) {
    return (
      <div role="status" data-keeps-panel className={`${PLACE} ${COLORS.refused}`}>
        {inShort(request)} was sent. What becomes of it appears here.
      </div>
    )
  }
  return (
    <div role="alert" data-keeps-panel className={`${PLACE} ${COLORS[outcome.kind]}`}>
      <div className="text-sm font-semibold">{HEADINGS[outcome.kind]}</div>
      <div>{inShort(request)}</div>
      {outcome.message && <p>{outcome.message}</p>}
      {outcome.advice && <p>{outcome.advice}</p>}
      {outcome.kind === 'unclear' && (
        <p>
          Look at your open positions and orders first. If you ask again within a day, the server says what became of
          the request, and does not carry it out twice. One that never arrived is sent then.
        </p>
      )}
      {outcome.details && (
        <pre className="max-h-48 overflow-auto whitespace-pre-wrap break-words rounded bg-slate-950/60 p-2 text-[11px]">
          {formatToolResult(outcome.details)}
        </pre>
      )}
      <div className="flex justify-end gap-2">
        {outcome.kind === 'unclear' && (
          <button type="button" className={BUTTON} onClick={() => run.send(request)}>
            Ask again
          </button>
        )}
        <button type="button" className={BUTTON} onClick={run.dismiss}>
          I have seen this
        </button>
      </div>
    </div>
  )
}

const PLACE = 'fixed inset-x-2 top-16 z-40 mx-auto max-w-lg space-y-2 rounded-lg border px-4 py-3 text-xs shadow-2xl'
const BUTTON = 'min-h-9 rounded border border-current px-3 py-1.5 text-xs font-medium hover:bg-white/10'
