import type { ReadyResponse } from '../types'

export type ConnectionStatus = {
  kind: 'checking' | 'ok' | 'api-down' | 'no-access' | 'mt5-not-ready'
  label: string
  /** The reason, for the tooltip. */
  hint: string
}

const REASONS: Record<string, string> = {
  mt5_connection_error: 'The MT5 terminal does not answer. Start it and log in, on the computer of the server.',
  mt5_broker_connection_error: 'The MT5 terminal runs, but has no connection to the broker.',
}

/** What the last answer of /ready means, or the failure to get one. A server that asks for its token does run. */
export function connectionStatus(
  ready: ReadyResponse | undefined, failure: string | null, needsToken = false
): ConnectionStatus {
  const reason = failure?.replace(/\.$/, '')
  if (reason && needsToken) return { kind: 'no-access', label: 'No access', hint: `${reason}. Enter the token of the server under Auth.` }
  if (reason) return { kind: 'api-down', label: 'API down', hint: `${reason}. Does mtdata-webapi run?` }
  if (!ready) return { kind: 'checking', label: 'Connecting…', hint: 'Asking whether MT5 can be used.' }
  if (ready.ready) return { kind: 'ok', label: 'Connected', hint: 'The server and MT5 answer.' }
  const code = ready.components.mt5_connection.error_code ?? ''
  return { kind: 'mt5-not-ready', label: 'MT5 not ready', hint: REASONS[code] ?? 'The server answers, but MT5 cannot be used.' }
}
