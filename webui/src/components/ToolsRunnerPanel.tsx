import { useMemo, useState } from 'react'
import { useMutation, useQuery } from '@tanstack/react-query'
import { getErrorMessage, getTool, invokeTool, listTools, toolRunError } from '../api/client'
import { sessionStripQuery } from '../api/queries'
import type { LiveRun } from '../hooks/useLiveRun'
import {
  defaultParamValues,
  effectiveDryRun,
  filterToolCatalog,
  formatToolResult,
  humanizeIdentifier,
  invocationNeedsConfirmation,
  shapeInvokeArguments,
  schemaToToolFields,
  toolChangesTradingState,
  toolIsRunnable,
  uniqueCategories,
  type ToolCatalogEntry,
  type ToolParamValues,
} from '../lib/toolCatalog'
import type { LayoutBreakpoint } from '../lib/layout'
import { WorkspacePanelShell } from './WorkspacePanelShell'

type Props = {
  open: boolean
  onClose: () => void
  layoutBreakpoint?: LayoutBreakpoint
  /** Prefill symbol into forms that expose a symbol field */
  symbol?: string
  timeframe?: string
  /** Sends requests that trade, and keeps their outcome outside this panel. */
  live: LiveRun
}

/** Where a live request goes. */
function AccountLine({ symbol }: { symbol: string }) {
  const { data } = useQuery(sessionStripQuery(symbol))
  const account = data?.account
  if (!account) return <p className="text-amber-200">The account is not known.</p>
  return (
    <p>
      {account.server} ·{' '}
      <strong className={account.is_demo ? 'text-emerald-300' : 'text-rose-300'}>
        {account.is_demo ? 'Demo account' : 'Real account'}
      </strong>
    </p>
  )
}

export function ToolOmissionNotice({ tool }: { tool: ToolCatalogEntry }) {
  const rationale = tool.safety?.omit_rationale?.trim()
  if (!rationale) return null
  return (
    <div
      className="text-xs text-amber-100 bg-amber-950/40 border border-amber-800 rounded-lg px-3 py-2"
      role="note"
    >
      <span className="font-medium">Not available in the synchronous Tools runner.</span>{' '}
      {rationale}
    </div>
  )
}

export function ToolsRunnerPanel({
  open,
  onClose,
  layoutBreakpoint = 'desktop',
  symbol = '',
  timeframe = 'H1',
  live,
}: Props) {
  const [search, setSearch] = useState('')
  const [category, setCategory] = useState('')
  const [selectedName, setSelectedName] = useState<string | null>(null)
  const [drafts, setDrafts] = useState<Record<string, ToolParamValues>>({})
  const [confirm, setConfirm] = useState(false)
  const run = useMutation({
    mutationFn: (request: { tool: string; args: Record<string, unknown>; confirm: boolean; content: string }) =>
      invokeTool(request.tool, { arguments: request.args, confirm: request.confirm }),
  })

  const catalogQuery = useQuery({
    queryKey: ['tools-catalog'],
    queryFn: ({ signal }) => listTools({}, signal),
    enabled: open,
    staleTime: 60_000,
  })

  const tools = catalogQuery.data?.tools ?? []
  const categories = useMemo(() => uniqueCategories(tools), [tools])
  const filtered = useMemo(
    () => filterToolCatalog(tools, { search, category }),
    [tools, search, category]
  )

  const detailQuery = useQuery({
    queryKey: ['tool-detail', selectedName],
    queryFn: ({ signal }) => getTool(selectedName!, signal),
    enabled: open && !!selectedName,
    staleTime: 30_000,
  })

  const selected: ToolCatalogEntry | null = detailQuery.data?.tool ?? null
  const fields = useMemo(
    () => schemaToToolFields(selected?.input_schema),
    [selected?.input_schema]
  )

  const formKey = `${selectedName}|${symbol}|${timeframe}`
  const presets = useMemo(() => {
    const next = defaultParamValues(fields)
    if (symbol && 'symbol' in next && !next.symbol) next.symbol = symbol
    if (timeframe && 'timeframe' in next && !next.timeframe) next.timeframe = timeframe
    return next
  }, [fields, symbol, timeframe])
  const values = drafts[formKey] ?? presets
  const change = (changes: ToolParamValues) => {
    setDrafts((previous) => ({ ...previous, [formKey]: { ...values, ...changes } }))
    setConfirm(false)
  }

  const args = shapeInvokeArguments(fields, values)
  const trades = toolChangesTradingState(selected)
  const isLive = trades && effectiveDryRun(fields, values) !== true
  // An answer is shown only beside the settings that it belongs to. A preview also holds for the live request.
  const { dry_run: _mode, ...settings } = args
  const content = JSON.stringify([selectedName, trades ? settings : args])
  const isAnswer = run.variables?.content === content
  const response = isAnswer ? run.data : undefined
  const isRunning = isAnswer && run.isPending
  const runError = response ? toolRunError(response) : isAnswer && run.error ? getErrorMessage(run.error) : null
  const previewed = trades && response !== undefined && runError === null

  const submit = () => {
    if (!selected?.name) return
    setConfirm(false)
    if (isLive) {
      live.send({ tool: selected.name, args })
      run.reset()
      change({ dry_run: 'true' })
    } else {
      run.mutate({ tool: selected.name, args, confirm, content })
    }
  }

  const needsConfirm = invocationNeedsConfirmation(selected, fields, values)
  const runnable = toolIsRunnable(selected)
  const registeredCount =
    catalogQuery.data?.pagination?.total ?? catalogQuery.data?.count ?? tools.length

  return (
    <WorkspacePanelShell
      open={open}
      onClose={onClose}
      layoutBreakpoint={layoutBreakpoint}
      label="Tools runner"
      dismissLabel="Dismiss tools panel"
      closeLabel="Close tools panel"
      header={
        <div>
          <h2 className="text-sm font-semibold text-slate-100">All tools</h2>
          <p className="text-[11px] text-slate-500">
            {registeredCount} registered · schema-driven runner
          </p>
        </div>
      }
      bodyClassName="flex-1 min-h-0 flex flex-col md:flex-row overflow-hidden"
      dialogData={{ 'data-tools-runner': '' }}
    >
          <div className="md:w-2/5 border-b md:border-b-0 md:border-r border-slate-800 flex flex-col min-h-0 max-h-[40vh] md:max-h-none">
            <div className="p-3 space-y-2 shrink-0">
              <input
                className="w-full bg-slate-800 text-slate-200 text-sm rounded-lg px-3 py-2 border border-slate-700"
                placeholder="Search tools…"
                value={search}
                onChange={(event) => setSearch(event.target.value)}
                aria-label="Search tools"
              />
              <select
                className="w-full bg-slate-800 text-slate-200 text-xs rounded-lg px-2 py-1.5 border border-slate-700"
                value={category}
                onChange={(event) => setCategory(event.target.value)}
                aria-label="Filter by category"
              >
                <option value="">All categories</option>
                {categories.map((item) => (
                  <option key={item} value={item}>
                    {humanizeIdentifier(item)}
                  </option>
                ))}
              </select>
            </div>

            <div className="flex-1 overflow-y-auto min-h-0">
              {catalogQuery.isLoading && (
                <p className="px-3 py-2 text-xs text-slate-500">Loading catalog…</p>
              )}
              {catalogQuery.error && (
                <p className="px-3 py-2 text-xs text-rose-300">{getErrorMessage(catalogQuery.error)}</p>
              )}
              {!catalogQuery.isLoading && filtered.length === 0 && (
                <p className="px-3 py-2 text-xs text-slate-500">No tools match this filter.</p>
              )}
              <ul className="pb-2">
                {filtered.map((tool) => {
                  const active = tool.name === selectedName
                  return (
                    <li key={tool.name}>
                      <button
                        type="button"
                        className={`w-full text-left px-3 py-2 text-xs border-l-2 ${
                          active
                            ? 'bg-slate-800/80 border-sky-500 text-sky-200'
                            : 'border-transparent text-slate-300 hover:bg-slate-800/50'
                        }`}
                        onClick={() => {
                          setSelectedName(tool.name)
                          setConfirm(false)
                        }}
                      >
                        <div className="font-medium truncate">{tool.name}</div>
                        <div className="text-[10px] text-slate-500 truncate">
                          {tool.category}
                          {tool.surface === 'dedicated_ui' ? ' · dedicated UI' : ''}
                          {tool.safety?.requires_bearer_auth ? ' · auth' : ''}
                          {tool.safety?.requires_confirmation ? ' · confirm' : ''}
                          {tool.enabled === false ? ' · disabled' : ''}
                        </div>
                      </button>
                    </li>
                  )
                })}
              </ul>
            </div>
          </div>

          <div className="flex-1 overflow-y-auto p-4 space-y-3 min-h-0">
            {!selectedName && (
              <div className="text-sm text-slate-400">
                Select a tool to configure parameters and run it against the live Web API.
              </div>
            )}

            {selectedName && detailQuery.isLoading && (
              <p className="text-xs text-slate-500">Loading parameter schema…</p>
            )}

            {detailQuery.error && (
              <div className="text-sm text-rose-300 bg-rose-950/40 border border-rose-900 rounded-lg px-3 py-2">
                {getErrorMessage(detailQuery.error)}
              </div>
            )}

            {selected && (
              <>
                <div>
                  <h3 className="text-sm font-semibold text-slate-100">{selected.name}</h3>
                  {selected.description && (
                    <p className="text-xs text-slate-400 mt-1">{selected.description}</p>
                  )}
                  <div className="mt-2 flex flex-wrap gap-1.5 text-[10px]">
                    <span className="badge badge-info">{selected.category || 'tool'}</span>
                    <span className="badge badge-info">{selected.surface || 'generic_runner'}</span>
                    {selected.safety?.dedicated_path && (
                      <span className="badge badge-success" title="Also available as dedicated UI">
                        UI: {selected.safety.dedicated_path}
                      </span>
                    )}
                  </div>
                </div>

                {selected.safety?.warning && (
                  <div
                    className="text-xs text-amber-200 bg-amber-950/40 border border-amber-800 rounded-lg px-3 py-2"
                    role="note"
                  >
                    {selected.safety.warning}
                  </div>
                )}

                {selected.safety?.requires_bearer_auth && (
                  <div
                    className="text-xs text-sky-200 bg-sky-950/40 border border-sky-800 rounded-lg px-3 py-2"
                    role="note"
                  >
                    This mutation-capable tool requires WEBAPI_AUTH_TOKEN on the
                    server and a matching Bearer token in the toolbar Auth control,
                    including for dry-run previews.
                  </div>
                )}

                <ToolOmissionNotice tool={selected} />

                {selected.enabled === false && (
                  <div className="text-xs text-slate-400 bg-slate-900 border border-slate-700 rounded-lg px-3 py-2">
                    Disabled
                    {selected.enable_env ? ` (set ${selected.enable_env}=1)` : ''}.
                    {selected.why_disabled ? ` ${selected.why_disabled}` : ''}
                  </div>
                )}

                <div className="space-y-2">
                  <div className="text-xs font-medium text-slate-300">Parameters</div>
                  {fields.length === 0 && (
                    <p className="text-xs text-slate-500">
                      No parameters required — run with an empty argument set.
                    </p>
                  )}
                  {fields.map((field) => (
                    <label key={field.name} className="block text-[11px] text-slate-500">
                      <span className="flex items-center gap-1">
                        {humanizeIdentifier(field.name)}
                        {field.required && <span className="text-rose-400">*</span>}
                        {field.type && <span className="text-slate-600">· {field.type}</span>}
                      </span>
                      {field.description && (
                        <span className="block text-[10px] text-slate-600 mb-0.5">{field.description}</span>
                      )}
                      <input
                        className="mt-0.5 w-full bg-slate-800 text-slate-200 text-xs rounded px-2 py-1.5 border border-slate-700"
                        value={values[field.name] ?? ''}
                        onChange={(event) => change({ [field.name]: event.target.value })}
                        placeholder={field.default !== undefined && field.default !== null ? String(field.default) : ''}
                        disabled={!runnable || isRunning}
                      />
                    </label>
                  ))}
                </div>

                {needsConfirm && (
                  <div className="space-y-2 rounded-lg border border-amber-900 bg-amber-950/30 px-3 py-2 text-xs text-amber-200">
                    {isLive && <AccountLine symbol={symbol} />}
                    {isLive && !previewed && (
                      <p>Run a preview of exactly these settings first: set Dry Run to true and run the tool.</p>
                    )}
                    {isLive && live.request && <p>First confirm that you have seen what became of the last request.</p>}
                    <label className="flex items-start gap-2">
                      <input
                        type="checkbox"
                        className="mt-0.5"
                        checked={confirm}
                        onChange={(event) => setConfirm(event.target.checked)}
                        disabled={isRunning}
                      />
                      <span>
                        I understand this tool can mutate trading or stored state, and I confirm running it with the
                        parameters above.
                      </span>
                    </label>
                  </div>
                )}

                <button
                  type="button"
                  className="w-full bg-sky-600 hover:bg-sky-500 text-white text-sm font-medium py-2 rounded-lg disabled:opacity-50"
                  disabled={
                    !runnable || isRunning || (needsConfirm && !confirm) || (isLive && (!previewed || !!live.request))
                  }
                  onClick={submit}
                >
                  {isRunning ? 'Running…' : isLive ? 'Send live' : trades ? 'Preview' : needsConfirm ? 'Run with confirmation' : 'Run tool'}
                </button>

                {runError && (
                  <div className="text-sm text-rose-300 bg-rose-950/40 border border-rose-900 rounded-lg px-3 py-2 whitespace-pre-wrap break-words">
                    {runError}
                  </div>
                )}

                {response && (
                  <div className="space-y-1">
                    <div className={`text-xs font-medium ${runError ? 'text-amber-300' : 'text-emerald-300'}`}>Result</div>
                    <pre className="text-[11px] text-slate-200 bg-slate-950 border border-slate-800 rounded-lg p-3 overflow-auto max-h-72 whitespace-pre-wrap break-words">
                      {formatToolResult(response.result ?? response)}
                    </pre>
                  </div>
                )}
              </>
            )}
          </div>
    </WorkspacePanelShell>
  )
}
