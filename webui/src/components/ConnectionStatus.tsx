import { useQuery } from '@tanstack/react-query'
import { isAxiosError } from 'axios'
import { getErrorMessage, getHealth, getReady } from '../api/client'
import { connectionStatus, type ConnectionStatus as Status } from '../lib/connectionStatus'

const COLORS: Record<Status['kind'], { chip: string; dot: string }> = {
  checking: { chip: 'border-slate-700 text-slate-300', dot: 'animate-pulse bg-slate-500' },
  ok: { chip: 'border-emerald-800 bg-emerald-950/80 text-emerald-300', dot: 'bg-emerald-400' },
  'api-down': { chip: 'border-rose-800 bg-rose-950/80 text-rose-300', dot: 'bg-rose-400' },
  'no-access': { chip: 'border-amber-800 bg-amber-950/80 text-amber-300', dot: 'bg-amber-400' },
  'mt5-not-ready': { chip: 'border-amber-800 bg-amber-950/80 text-amber-300', dot: 'bg-amber-400' },
}

export function ConnectionStatus() {
  const { data, error } = useQuery({
    queryKey: ['ready'],
    queryFn: ({ signal }) => getReady(signal),
    refetchInterval: 30_000,
    retry: 1,
  })
  const status = isAxiosError(error) ? error.response?.status : undefined
  const { kind, label, hint } = connectionStatus(data, error && getErrorMessage(error), status === 401 || status === 403)
  return (
    <div
      className={`inline-flex items-center gap-1.5 rounded-lg border px-2 py-1 text-[11px] font-medium ${COLORS[kind].chip}`}
      title={hint}
      role="status"
      data-connection-kind={kind}
    >
      <span className={`h-1.5 w-1.5 shrink-0 rounded-full ${COLORS[kind].dot}`} aria-hidden />
      <span className="hidden whitespace-nowrap sm:inline">{label}</span>
      <span className="whitespace-nowrap sm:hidden">{{ ok: 'OK', checking: '…' }[kind as string] ?? '!'}</span>
    </div>
  )
}

/** The page is built apart from the server. After an update of only one of them, they misread each other. */
export function VersionNotice() {
  const { data } = useQuery({
    queryKey: ['health'],
    queryFn: ({ signal }) => getHealth(signal),
    refetchInterval: 5 * 60_000,
    retry: false,
  })
  const built = import.meta.env.VITE_COMMIT
  if (!built || !data?.webui_commit || data.webui_commit === built) return null
  return (
    <p role="status" className="bg-amber-900 px-3 py-1 text-xs text-amber-50">
      This page and the server come from different versions. Run npm run build in webui/, restart mtdata-webapi, and reload
      this page.
    </p>
  )
}
