import { useMemo, useState, type ReactNode } from 'react'
import { useMutation, useQuery } from '@tanstack/react-query'
import { getErrorMessage, getTool, invokeTool, listTools, toolRunError } from '../api/client'
import { sessionStripQuery } from '../api/queries'
import type { LiveRun } from '../hooks/useLiveRun'
import { inWords } from '../lib/format'
import type { LayoutBreakpoint } from '../lib/layout'
import {
  filterToolCatalog,
  formatToolResult,
  toolFields,
  toolIsRunnable,
  toolPresets,
  uniqueCategories,
} from '../lib/toolCatalog'
import { readValues } from '../lib/typedText'
import { ParameterInputs } from './fields'
import { ErrorBox } from './ResultFeedbackPanel'
import { WorkspacePanelShell } from './WorkspacePanelShell'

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

export function ToolsRunnerPanel({ open, onClose, layoutBreakpoint, symbol, timeframe, live }: {
  open: boolean
  onClose: () => void
  layoutBreakpoint?: LayoutBreakpoint
  /** What is on the chart. Forms start with it. */
  symbol: string
  timeframe: string
  /** Sends requests that trade, and keeps their outcome outside this panel. */
  live: LiveRun
}) {
  const [search, setSearch] = useState('')
  const [category, setCategory] = useState('')
  const [selectedName, setSelectedName] = useState('')
  const [drafts, setDrafts] = useState<Record<string, Record<string, string>>>({})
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
  const filtered = filterToolCatalog(tools, { search, category })

  const detailQuery = useQuery({
    queryKey: ['tool-detail', selectedName],
    queryFn: ({ signal }) => getTool(selectedName, signal),
    enabled: open && selectedName !== '',
    staleTime: 30_000,
  })
  const selected = detailQuery.data?.tool
  const { requires_confirmation: changesSomething, is_live_trade_mutation: trades = false, ...safety } = selected?.safety ?? {}
  const fields = useMemo(() => toolFields(selected?.input_schema), [selected?.input_schema])

  // Prices and volumes belong to one symbol, so each chart has its own form.
  const form = `${selectedName} ${symbol} ${timeframe}`
  const draft = drafts[form] ?? toolPresets(fields, { symbol, timeframe })
  const change = (changes: Record<string, string>) => {
    setDrafts((previous) => ({ ...previous, [form]: { ...draft, ...changes } }))
    setConfirm(false)
  }

  const { values: args, errors } = readValues(draft, fields)
  const isPreview = (args.dry_run ?? fields.find((field) => field.name === 'dry_run')?.default) === true
  const isLive = trades && !isPreview
  const needsConfirm = changesSomething === true && !isPreview
  // An answer is shown only beside the settings that it belongs to. A preview also holds for the live request.
  const { dry_run: _mode, ...settings } = args
  const content = JSON.stringify([selectedName, trades ? settings : args])
  const isAnswer = run.variables?.content === content
  const response = isAnswer ? run.data : undefined
  const isRunning = isAnswer && run.isPending
  const runError = response ? toolRunError(response) : isAnswer && run.error ? getErrorMessage(run.error) : null
  const previewed = trades && response !== undefined && runError === null
  const canRun = selected !== undefined && toolIsRunnable(selected) && !isRunning && !Object.keys(errors).length
    && (!needsConfirm || confirm) && (!isLive || (previewed && !live.request))

  const submit = () => {
    setConfirm(false)
    if (isLive) {
      live.send({ tool: selectedName, args })
      run.reset()
      change({ dry_run: 'true' })
    } else {
      run.mutate({ tool: selectedName, args, confirm, content })
    }
  }

  return (
    <WorkspacePanelShell
      open={open}
      onClose={onClose}
      layoutBreakpoint={layoutBreakpoint}
      label="Tools runner"
      closeLabel="Close tools panel"
      header={
        <div>
          <h2 className="text-sm font-semibold text-slate-100">All tools</h2>
          <p className="text-[11px] text-slate-400">{tools.length} tools of the server</p>
        </div>
      }
      bodyClassName="flex min-h-0 flex-1 flex-col overflow-hidden md:flex-row"
    >
      <div className="flex max-h-[40vh] min-h-0 flex-col border-b border-slate-800 md:max-h-none md:w-2/5 md:border-b-0 md:border-r">
        <div className="shrink-0 space-y-2 p-3">
          <input
            className="input"
            placeholder="Search tools…"
            value={search}
            onChange={(event) => setSearch(event.target.value)}
            aria-label="Search tools"
          />
          <select
            className="input text-xs"
            value={category}
            onChange={(event) => setCategory(event.target.value)}
            aria-label="Filter by category"
          >
            <option value="">All categories</option>
            {uniqueCategories(tools).map((item) => <option key={item} value={item}>{inWords(item)}</option>)}
          </select>
        </div>

        <div className="min-h-0 flex-1 overflow-y-auto pb-2">
          {catalogQuery.isLoading && <p className="px-3 py-2 text-xs text-slate-400">Loading…</p>}
          {catalogQuery.error && <p className="px-3 py-2 text-xs text-rose-300">{getErrorMessage(catalogQuery.error)}</p>}
          {catalogQuery.data && filtered.length === 0 && (
            <p className="px-3 py-2 text-xs text-slate-400">No tool matches.</p>
          )}
          <ul>
            {filtered.map((tool) => {
              const isSelected = tool.name === selectedName
              return (
                <li key={tool.name}>
                  <button
                    type="button"
                    aria-current={isSelected}
                    className={`w-full border-l-2 px-3 py-2 text-left text-xs ${
                      isSelected
                        ? 'border-sky-500 bg-slate-800/80 text-sky-200'
                        : 'border-transparent text-slate-200 hover:bg-slate-800/50'
                    }`}
                    onClick={() => {
                      setSelectedName(tool.name)
                      setConfirm(false)
                    }}
                  >
                    <span className="block truncate font-medium">{tool.name}</span>{' '}
                    <span className="block truncate text-[11px] text-slate-400">
                      {inWords(tool.category ?? '')}
                      {tool.enabled === false && ' · disabled'}
                    </span>
                  </button>
                </li>
              )
            })}
          </ul>
        </div>
      </div>

      <div className="min-h-0 flex-1 space-y-3 overflow-y-auto p-4">
        {!selectedName && <p className="text-sm text-slate-300">Choose a tool.</p>}
        {selectedName && detailQuery.isLoading && <p className="text-xs text-slate-400">Loading…</p>}
        {detailQuery.error && <ErrorBox>{getErrorMessage(detailQuery.error)}</ErrorBox>}

        {selected && (
          <>
            <div>
              <h3 className="break-words text-sm font-semibold text-slate-100">{selected.name}</h3>
              {selected.description && <p className="mt-1 text-xs text-slate-300">{selected.description}</p>}
            </div>

            {safety.omit_rationale && <Note>Not available on this page. {safety.omit_rationale}</Note>}
            {selected.enabled === false && (
              <Note>
                Disabled{selected.enable_env && `, until the server has ${selected.enable_env}=1`}. {selected.why_disabled}
              </Note>
            )}
            {safety.warning && <Note>{safety.warning}</Note>}
            {safety.requires_bearer_auth && (
              <p className="text-xs text-slate-400">
                The server needs a token for this tool, also for previews: WEBAPI_AUTH_TOKEN there, and the same under Auth.
              </p>
            )}

            <ParameterInputs definitions={fields} draft={draft} onText={(name, text) => change({ [name]: text })} />

            {needsConfirm && (
              <div className="space-y-2 rounded-lg border border-amber-900 bg-amber-950/30 px-3 py-2 text-xs text-amber-200">
                {isLive && <AccountLine symbol={symbol} />}
                {isLive && !previewed && <p>First run a preview of exactly these settings, with dry_run on true.</p>}
                {isLive && live.request && <p>First confirm that you have seen what became of the last request.</p>}
                <label className="flex items-start gap-2">
                  <input
                    type="checkbox"
                    className="mt-0.5"
                    checked={confirm}
                    onChange={(event) => setConfirm(event.target.checked)}
                  />
                  <span>
                    {isLive
                      ? 'This changes orders or positions of the account. I want that, with the settings above.'
                      : 'This changes what the server has stored or runs. I want that, with the settings above.'}
                  </span>
                </label>
              </div>
            )}

            <button type="button" className="btn w-full" disabled={!canRun} onClick={submit}>
              {isRunning ? 'Running…' : isLive ? 'Send live' : trades ? 'Preview' : 'Run tool'}
            </button>

            {runError && <ErrorBox>{runError}</ErrorBox>}
            {response && (
              <pre
                className="max-h-72 overflow-auto whitespace-pre-wrap break-words rounded-lg border border-slate-800 bg-slate-950 p-3 text-[11px] text-slate-200"
              >
                {formatToolResult(response.result ?? response)}
              </pre>
            )}
          </>
        )}
      </div>
    </WorkspacePanelShell>
  )
}

function Note({ children }: { children: ReactNode }) {
  return (
    <p role="note" className="rounded-lg border border-amber-800 bg-amber-950/40 px-3 py-2 text-xs text-amber-100">
      {children}
    </p>
  )
}
