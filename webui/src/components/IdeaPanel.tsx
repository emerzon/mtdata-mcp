import type { ChartWorkspace } from '../features/chart-workspace/useChartWorkspace'
import { IDEA_FIELDS } from '../hooks/useIdea'
import { outputWarningMessage } from '../lib/compactForecast'
import { priceDecimals } from '../lib/decimals'
import { ideaPlans, isRefused } from '../lib/geometryOverlays'
import type { LayoutBreakpoint } from '../lib/layout'
import type { TradeIdeaPayload, TradePlan } from '../types'
import { CommissionField, Field, NumberField } from './fields'
import { ErrorBox, ResultHeading } from './ResultFeedbackPanel'
import { WorkspacePanelShell } from './WorkspacePanelShell'

const NUMBERS = [
  ['horizon', 'Horizon', undefined],
  ['risk_pct', 'Risk %', undefined],
  ['stop_loss_pct', 'Stop distance %', 'Auto'],
  ['take_profit_pct', 'Target distance %', 'Auto'],
] as const

export function IdeaPanel({ open, onClose, workspace, layoutBreakpoint }: {
  open: boolean
  onClose: () => void
  workspace: ChartWorkspace
  layoutBreakpoint?: LayoutBreakpoint
}) {
  const { symbol, idea } = workspace
  const { form, change, shown } = idea
  return (
    <WorkspacePanelShell
      open={open}
      onClose={onClose}
      layoutBreakpoint={layoutBreakpoint}
      label="Trade idea panel"
      closeLabel="Close idea panel"
      header={
        <div>
          <h2 className="text-sm font-medium text-slate-100">Idea</h2>
          <p className="text-[11px] text-slate-400">Preview-only research. Cannot place an order.</p>
        </div>
      }
      bodyClassName="flex-1 overflow-y-auto overscroll-contain p-4 min-h-0 space-y-3"
    >
      <Field
        label="Direction"
        note={form.direction === 'auto' ? 'Plans both sides. Forecasts cannot choose one reliably.' : 'Checks the order, too.'}
      >
        {(control) => (
          <select
            {...control}
            value={form.direction}
            onChange={(event) => change({ direction: event.target.value as typeof form.direction })}
          >
            <option value="auto">Both sides</option>
            <option value="long">Long</option>
            <option value="short">Short</option>
          </select>
        )}
      </Field>
      <div className="grid grid-cols-2 gap-2">
        {NUMBERS.map(([name, label, placeholder]) => (
          <NumberField
            key={name}
            label={label}
            text={form[name]}
            rule={IDEA_FIELDS[name]}
            placeholder={placeholder}
            onText={(text) => change({ [name]: text })}
          />
        ))}
      </div>
      <CommissionField
        text={form.commission_bps_per_side}
        onText={(text) => change({ commission_bps_per_side: text })}
      />

      <button
        type="button"
        className="btn w-full"
        disabled={!symbol || !idea.isValid || idea.isRunning}
        onClick={() => idea.compose()}
      >
        {idea.isRunning ? 'Composing…' : 'Compose idea'}
      </button>

      {idea.error && <ErrorBox>{idea.error}</ErrorBox>}
      {shown && (
        <div className="space-y-3">
          <ResultHeading
            at={shown.at}
            settings={`${shown.body.horizon} bars · risk ${shown.body.risk_pct}%`}
            commission={shown.body.commission_bps_per_side}
          />
          <IdeaResult idea={shown.answer} />
          <button type="button" className="text-xs text-sky-400 hover:text-sky-300" onClick={idea.clear}>
            Remove from the chart
          </button>
        </div>
      )}
    </WorkspacePanelShell>
  )
}

function IdeaResult({ idea }: { idea: TradeIdeaPayload }) {
  const plans = ideaPlans(idea)
  const prices = plans.flatMap(({ entry, stop_loss, take_profit }) => [entry, stop_loss, take_profit])
  // Not those of the chart, which can be empty.
  const decimals = priceDecimals(undefined, prices.filter((price) => price !== undefined))
  const refused = isRefused(idea)
  const heading = refused ? 'Refused' : idea.order_ready ? 'Order ready' : 'Both sides'
  return (
    <div className="space-y-3 text-xs text-slate-300">
      <div className={`rounded-lg border px-3 py-2 ${refused ? 'border-rose-800 bg-rose-950/50' : 'border-slate-700 bg-slate-800/50'}`}>
        <div className="text-sm font-medium text-slate-100">{heading}</div>
        {idea.decision && <p className="mt-1 leading-relaxed">{idea.decision}</p>}
      </div>
      {plans.map((plan) => <PlanTable key={plan.direction} plan={plan} decimals={decimals} />)}
      {(idea.warnings ?? []).map(outputWarningMessage).map((message) => (
        <p key={message} className="text-amber-200">{message}</p>
      ))}
    </div>
  )
}

const percent = (share: number | undefined) => (share === undefined ? undefined : `${Number((share * 100).toPrecision(2))}%`)

function PlanTable({ plan, decimals }: { plan: TradePlan; decimals: number }) {
  const price = (value: number | undefined) => value?.toFixed(decimals)
  const rows: [string, string | number | undefined][] = [
    ['Entry', price(plan.entry)],
    ['Target', price(plan.take_profit)],
    ['Stop', price(plan.stop_loss)],
    ['Volume', plan.volume],
    ['Costs', plan.cost_pct_of_risk === undefined ? undefined : `${plan.cost_pct_of_risk}% of the risk`],
    ['Target first', percent(plan.prob_tp_first)],
    ['Stop first', percent(plan.prob_sl_first)],
    ['Neither', percent(plan.prob_no_hit)],
  ]
  return (
    <div>
      <div className="mb-1 font-medium capitalize text-slate-100">{plan.direction}</div>
      <dl className="grid grid-cols-[auto_1fr_auto_1fr] gap-x-3 gap-y-1">
        {rows.filter(([, value]) => value !== undefined).map(([name, value]) => (
          <div key={name} className="contents">
            <dt className="text-slate-400">{name}</dt>
            <dd className="font-mono">{value}</dd>
          </div>
        ))}
      </dl>
    </div>
  )
}
