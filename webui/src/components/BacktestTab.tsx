import { useQuery } from '@tanstack/react-query'
import { getErrorMessage } from '../api/client'
import { forecastMethodsQuery } from '../api/queries'
import type { ChartWorkspace } from '../features/chart-workspace/useChartWorkspace'
import type { useRun } from '../hooks/useRun'
import { backtestResultFeedback, backtestVerdict, directionEvidence, type Evidence } from '../lib/compactForecast'
import {
  COMMISSION,
  HORIZON,
  SPACING,
  STEPS,
  scopedBacktestParams,
  sharedBacktestParamDefs,
  withMethodText,
  withText,
} from '../lib/forecastContracts'
import { formatSignedPercent } from '../lib/format'
import { readValues } from '../lib/typedText'
import type { BacktestBody, BacktestResult, DenoiseSpecUI } from '../types'
import { FilterSetting } from './DenoiseModal'
import { AdvancedOptions, CommissionField, NumberField, ParameterInputs } from './fields'
import { ErrorBox, ResultFeedbackPanel, ResultHeading } from './ResultFeedbackPanel'

export const BACKTEST_FORM = {
  methods: ['ensemble', 'theta', 'ses'],
  horizon: '12',
  // Blank leaves the choice to the backtest.
  steps: '',
  spacing: '',
  commission_bps_per_side: '',
  denoise: undefined as DenoiseSpecUI | undefined,
  sharedParams: {} as Record<string, unknown>,
  paramsByMethod: {} as Record<string, Record<string, unknown>>,
}

type Form = typeof BACKTEST_FORM

export function BacktestTab({ workspace, form, onForm, run }: {
  workspace: ChartWorkspace
  form: Form
  onForm: (form: Form) => void
  run: ReturnType<typeof useRun<BacktestBody, BacktestResult>>
}) {
  const { symbol, timeframe } = workspace
  const { data: catalog, error: catalogError } = useQuery(forecastMethodsQuery)
  const methods = catalog?.methods ?? []
  const change = (changes: Partial<Form>) => onForm({ ...form, ...changes })

  const { params, params_per_method, errors: paramErrors } =
    scopedBacktestParams(form.methods, methods, form.sharedParams, form.paramsByMethod)
  const { horizon, steps, spacing, commission_bps_per_side } = form
  const { values, errors: numberErrors } = readValues(
    { horizon, steps, spacing, commission_bps_per_side }, [HORIZON, STEPS, SPACING, COMMISSION]
  )
  const hasParamErrors = Object.keys(paramErrors).length > 0
  const canRun = Boolean(symbol && form.methods.length) && !run.isRunning && !hasParamErrors && !Object.keys(numberErrors).length
  const start = () => run.start({
    symbol, timeframe, ...values, methods: form.methods, denoise: form.denoise, params, params_per_method,
  })

  const sharedDefinitions = sharedBacktestParamDefs(form.methods, methods)
  const withParams = methods.filter((item) => form.methods.includes(item.method) && item.params.length > 0)
  const { shown } = run

  return (
    <div className="space-y-4">
      <div className="grid grid-cols-3 gap-2">
        <NumberField label="Horizon" text={form.horizon} rule={HORIZON} onText={(horizon) => change({ horizon })} />
        <NumberField label="Test points" text={form.steps} rule={STEPS} placeholder="Auto" onText={(steps) => change({ steps })} />
        <NumberField label="Spacing" text={form.spacing} rule={SPACING} placeholder="Auto" onText={(spacing) => change({ spacing })} />
      </div>
      <p className="text-[11px] text-slate-400">
        Test points are past moments to forecast from: results from fewer than 50 are mostly luck. Spacing is the bars
        from one to the next, at least the horizon.
      </p>

      <div role="group" aria-label="Methods to compare">
        <div className="mb-2 text-xs text-slate-400">Methods to compare</div>
        <div className="flex flex-wrap gap-1">
          {methods.filter((item) => item.available).map(({ method }) => {
            const isSelected = form.methods.includes(method)
            return (
              <button
                key={method}
                type="button"
                aria-pressed={isSelected}
                className={`rounded px-2 py-1 text-xs ${
                  isSelected ? 'bg-sky-700 text-white' : 'bg-slate-800 text-slate-300 hover:bg-slate-700'
                }`}
                onClick={() => change({
                  methods: isSelected ? form.methods.filter((item) => item !== method) : [...form.methods, method],
                })}
              >
                {method}
              </button>
            )
          })}
        </div>
      </div>

      <AdvancedOptions hasErrors={hasParamErrors || COMMISSION.name in numberErrors}>
        <CommissionField
          text={commission_bps_per_side}
          onText={(text) => change({ commission_bps_per_side: text })}
        />
        <FilterSetting value={form.denoise} onChange={(denoise) => change({ denoise })} />
        {sharedDefinitions.length > 0 && (
          <>
            <p className="text-xs text-slate-400">
              <span className="text-slate-200">All selected methods.</span> What you enter for a single one below
              counts more.
            </p>
            <ParameterInputs
              definitions={sharedDefinitions}
              draft={form.sharedParams}
              onText={(name, text) => change({ sharedParams: withText(form.sharedParams, name, text) })}
            />
          </>
        )}
        {withParams.map(({ method, params: definitions }) => (
          <div key={method} className="rounded-lg border border-slate-800 p-2">
            <div className="mb-2 text-xs font-medium text-slate-200">{method}</div>
            <ParameterInputs
              definitions={definitions}
              draft={form.paramsByMethod[method] ?? {}}
              onText={(name, text) => change({ paramsByMethod: withMethodText(form.paramsByMethod, method, name, text) })}
            />
          </div>
        ))}
        {withParams.length === 0 && <p className="text-xs text-slate-400">The selected methods have no parameters.</p>}
      </AdvancedOptions>

      {catalogError && <ErrorBox>Forecast methods: {getErrorMessage(catalogError)}</ErrorBox>}

      <button type="button" className="btn w-full" onClick={start} disabled={!canRun}>
        {run.isRunning ? 'Running Backtest...' : 'Run Backtest'}
      </button>

      {run.error && <ErrorBox>{run.error}</ErrorBox>}
      {shown && (
        <div className="space-y-2">
          <ResultHeading
            at={shown.at}
            settings={`${shown.body.methods?.join(', ')} · ${shown.body.horizon} bars`}
            commission={shown.body.commission_bps_per_side}
          />
          <ResultFeedbackPanel feedback={backtestResultFeedback(shown.answer)} />
          <BacktestTable result={shown.answer} />
        </div>
      )}
    </div>
  )
}

const EVIDENCE_COLORS: Record<Evidence, string> = {
  good: 'text-emerald-400',
  bad: 'text-rose-400',
  unclear: 'text-slate-300',
}

function BacktestTable({ result }: { result: BacktestResult }) {
  return (
    <div className="bg-slate-800/50 rounded-lg overflow-hidden">
      <table className="w-full text-xs">
        <thead>
          <tr className="text-slate-400 border-b border-slate-700">
            <th className="text-left px-2 py-2">Method</th>
            <th className="text-right px-2 py-2">Tests</th>
            <th className="text-right px-2 py-2">Error</th>
            <th className="text-right px-2 py-2">Direction</th>
            <th className="text-right px-2 py-2">Per trade</th>
          </tr>
        </thead>
        <tbody>
          {(result.ranked_methods ?? []).map((row) => {
            const verdict = backtestVerdict(row)
            const errorColor =
              row.verdict === 'better' ? 'good' : row.verdict === 'worse' ? 'bad' : 'unclear'
            const tests = row.successful_tests + (row.failed_tests ?? 0)
            const direction = row.avg_directional_accuracy
            return (
              <tr key={row.method} className="border-b border-slate-700/50 align-top">
                <td className="px-2 py-1.5 text-slate-200">
                  <div>{row.method}</div>
                  {verdict && <div className="text-[11px] text-slate-400">{verdict}</div>}
                  {row.error && (
                    <div className="max-w-48 truncate text-[11px] text-rose-300" title={row.error}>
                      {row.error}
                    </div>
                  )}
                </td>
                <td
                  className={`text-right px-2 py-1.5 font-mono ${
                    row.status === 'complete' ? 'text-slate-400' : 'text-amber-400'
                  }`}
                >
                  {row.successful_tests}/{tests}
                </td>
                <td className={`text-right px-2 py-1.5 font-mono ${EVIDENCE_COLORS[errorColor]}`}>
                  {formatSignedPercent(row.error_vs_benchmark_pct, 1)}
                </td>
                <td className={`text-right px-2 py-1.5 font-mono ${EVIDENCE_COLORS[directionEvidence(row)]}`}>
                  {direction == null ? '-' : `${(direction * 100).toFixed(0)}%`}
                </td>
                <td className="text-right px-2 py-1.5 font-mono text-slate-300">
                  {formatSignedPercent(row.avg_return_per_trade_pct, 3)}
                </td>
              </tr>
            )
          })}
        </tbody>
      </table>
      <p className="px-2 py-2 text-[11px] text-slate-400">
        {result.benchmark && `Error is compared with this forecast: ${result.benchmark.meaning} `}
        Direction is right 50% of the time by chance; it is coloured only if chance rarely explains it. Of many
        methods, one often looks good by luck. Per trade is the average result after trading costs, if at least 30
        forecasts expected more than a trade costs.
      </p>
    </div>
  )
}
