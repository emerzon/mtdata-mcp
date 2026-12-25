import type { ReactNode } from 'react'
import type { ResultFeedback } from '../lib/compactForecast'

export function ErrorBox({ children }: { children: ReactNode }) {
  return (
    <div role="alert" className="rounded-lg border border-rose-800 bg-rose-950/50 px-3 py-2 text-sm text-rose-200">
      {children}
    </div>
  )
}

/** What a result was asked for, and when: it stays while the form below or above it changes. */
export function ResultHeading({ settings, at }: { settings: string; at: number }) {
  const time = new Date(at).toLocaleTimeString('en-GB', { hour: '2-digit', minute: '2-digit' })
  return (
    <p className="text-xs text-slate-400">
      {settings} · computed at {time}
    </p>
  )
}

const COLORS = {
  success: 'border-emerald-800 bg-emerald-950/50 text-emerald-100',
  warning: 'border-amber-800 bg-amber-950/50 text-amber-100',
  error: 'border-rose-800 bg-rose-950/50 text-rose-200',
}

export function ResultFeedbackPanel({ feedback }: { feedback: ResultFeedback }) {
  return (
    <div
      className={`rounded-lg border px-3 py-2 text-xs ${COLORS[feedback.tone]}`}
      role={feedback.tone === 'error' ? 'alert' : 'status'}
    >
      <div className="font-medium">{feedback.summary}</div>
      {feedback.details.length > 0 && (
        <ul className="mt-1 list-disc space-y-0.5 pl-4">
          {feedback.details.map((detail) => <li key={detail}>{detail}</li>)}
        </ul>
      )}
    </div>
  )
}
