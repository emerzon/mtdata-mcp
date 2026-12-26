import { useState } from 'react'

/** What went wrong, or what to know about this chart. The user can put the messages away until others come. */
export function ChartMessages({ errors, warnings, notes }: { errors: string[]; warnings: string[]; notes: string[] }) {
  const [hidden, setHidden] = useState('')
  const all = [...errors, ...warnings, ...notes].join('\n')
  if (!all || all === hidden) return null
  const box = 'rounded-lg border px-3 py-2'
  return (
    // Below the values of the bar, which need two lines in a narrow chart.
    <div className="absolute left-2 top-12 z-10 flex max-w-xl items-start gap-1 pr-2 text-xs @xl:top-8">
      <div className="space-y-1">
        {errors.length > 0 && (
          <div role="alert" className={`${box} border-rose-800 bg-rose-950/95 text-rose-100`}>
            {errors.map((message) => <p key={message}>{message}</p>)}
          </div>
        )}
        {warnings.length > 0 && (
          <div role="status" className={`${box} border-amber-800 bg-amber-950/95 text-amber-100`}>
            {warnings.map((message) => <p key={message}>{message}</p>)}
          </div>
        )}
        {notes.length > 0 && (
          <div role="status" className={`${box} border-slate-700 bg-slate-900/95 text-slate-200`}>
            {notes.map((message) => <p key={message}>{message}</p>)}
          </div>
        )}
      </div>
      <button
        type="button"
        className="btn min-h-8 min-w-8 bg-slate-800 px-2 py-1 hover:bg-slate-700"
        aria-label="Hide messages"
        onClick={() => setHidden(all)}
      >
        ×
      </button>
    </div>
  )
}
