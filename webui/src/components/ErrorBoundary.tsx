import { Component, type ReactNode } from 'react'
import { clearStorage } from '../lib/storage'

type Props = {
  /** What it protects, for the message. */
  name: string
  /** A new value tries again, such as another symbol for the chart. */
  retryOn?: unknown
  children: ReactNode
}

/** Keeps the rest of the page alive if a part of it cannot be drawn. */
export class ErrorBoundary extends Component<Props, { error: Error | null }> {
  state = { error: null as Error | null }

  static getDerivedStateFromError(error: unknown) {
    return { error: error instanceof Error ? error : new Error(String(error)) }
  }

  componentDidUpdate(previous: Props) {
    if (this.state.error && previous.retryOn !== this.props.retryOn) this.setState({ error: null })
  }

  render() {
    const { error } = this.state
    if (!error) return this.props.children
    return (
      <div
        role="alert"
        className="absolute inset-x-3 top-3 z-20 mx-auto max-w-md space-y-3 rounded-lg border border-rose-800 bg-slate-900 p-4 text-sm text-slate-100 shadow-xl"
      >
        <p className="font-medium">{this.props.name} cannot be shown.</p>
        <p className="break-words font-mono text-xs text-slate-300">{error.message}</p>
        <button type="button" className="btn" onClick={() => this.setState({ error: null })}>
          Try again
        </button>
        <p className="text-xs text-slate-300">
          If that does not help, a stored setting can be the cause.{' '}
          <button
            type="button"
            className="text-sky-400 hover:text-sky-300"
            onClick={() => {
              clearStorage()
              location.reload()
            }}
          >
            Delete all settings of this page, also the watchlist, and reload
          </button>
        </p>
      </div>
    )
  }
}
