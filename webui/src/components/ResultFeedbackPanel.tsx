import type { ResultFeedback } from '../lib/compactForecast'

export function ResultFeedbackPanel({ feedback }: { feedback: ResultFeedback }) {
  const colors = {
    success: 'border-emerald-800 bg-emerald-950/50 text-emerald-200',
    warning: 'border-amber-800 bg-amber-950/50 text-amber-100',
    error: 'border-rose-800 bg-rose-950/50 text-rose-200',
  }
  return (
    <div
      className={`rounded-lg border px-3 py-2 text-xs ${colors[feedback.tone]}`}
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
