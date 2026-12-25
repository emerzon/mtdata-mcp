import { useQuery } from '@tanstack/react-query'
import { getErrorMessage, type forecastVolatility } from '../api/client'
import { volatilityMethodsQuery } from '../api/queries'
import type { ChartWorkspace } from '../features/chart-workspace/useChartWorkspace'
import type { useRun } from '../hooks/useRun'
import { HORIZON } from '../lib/forecastContracts'
import { formatDateTime, toUtcSec } from '../lib/time'
import { readText } from '../lib/typedText'
import { buildVolatilityRequest, volatilityProxyForMethod, volatilityResultMetrics } from '../lib/volatilityContracts'
import type { ForecastVolBody, VolatilityPayload } from '../types'
import { Field, NumberField } from './fields'
import { ErrorBox, ResultHeading } from './ResultFeedbackPanel'

export const VOLATILITY_FORM = { method: 'adaptive', horizon: '12', proxy: '' }

export function VolatilityTab({ workspace, form, onForm, run }: {
  workspace: ChartWorkspace
  form: typeof VOLATILITY_FORM
  onForm: (form: typeof VOLATILITY_FORM) => void
  run: ReturnType<typeof useRun<ForecastVolBody, VolatilityPayload>>
}) {
  const { symbol, timeframe, anchor, clock } = workspace
  const { data: catalog, error: catalogError } = useQuery(volatilityMethodsQuery)
  const selected = catalog?.methods.find((item) => item.method === form.method)
  const proxy = volatilityProxyForMethod(selected, form.proxy)
  const horizon = readText<number>(form.horizon, HORIZON).value
  const canRun = Boolean(symbol && selected?.available) && horizon !== undefined && !run.isRunning
  const start = (asOf?: number) => run.start(buildVolatilityRequest({
    symbol,
    timeframe,
    method: form.method,
    horizon,
    proxy: form.proxy,
    asOf: asOf === undefined ? undefined : formatDateTime(asOf),
    methodInfo: selected,
  }))
  const metrics = run.shown ? volatilityResultMetrics(run.shown.answer) : []

  return (
    <div className="space-y-4">
      <Field label="Method" note={selected?.description}>
        {(control) => (
          <select {...control} value={form.method} onChange={(event) => onForm({ ...form, method: event.target.value })}>
            {catalog?.methods.map((item) => (
              <option key={item.method} value={item.method} disabled={!item.available}>
                {item.method}
                {!item.available ? ' (unavailable)' : ''}
              </option>
            ))}
          </select>
        )}
      </Field>

      <div className={`grid gap-3 ${proxy ? 'grid-cols-2' : 'grid-cols-1'}`}>
        <NumberField
          label="Horizon"
          text={form.horizon}
          rule={HORIZON}
          onText={(text) => onForm({ ...form, horizon: text })}
        />
        {proxy && (
          <Field label="Proxy">
            {(control) => (
              <select {...control} value={proxy} onChange={(event) => onForm({ ...form, proxy: event.target.value })}>
                {(selected?.valid_proxies ?? []).map((value) => (
                  <option key={value} value={value}>{value.replace(/_/g, ' ')}</option>
                ))}
              </select>
            )}
          </Field>
        )}
      </div>

      {catalogError && <ErrorBox>Volatility methods: {getErrorMessage(catalogError)}</ErrorBox>}

      <div className="flex gap-2">
        <button type="button" className="btn flex-1" onClick={() => start()} disabled={!canRun}>
          {run.isRunning ? 'Running...' : 'From Now'}
        </button>
        <button
          type="button"
          className="btn flex-1 bg-slate-700 hover:bg-slate-600"
          title={anchor === undefined ? 'Click a candle first' : `From ${clock.label(anchor)}`}
          onClick={() => start(anchor)}
          disabled={!canRun || anchor === undefined}
        >
          From Anchor
        </button>
      </div>

      {run.error && <ErrorBox>{run.error}</ErrorBox>}
      {run.shown && (
        <div className="space-y-2 rounded-lg bg-slate-800/50 p-3 text-sm">
          <ResultHeading
            at={run.shown.at}
            settings={[
              run.shown.answer.method,
              run.shown.body.as_of ? `as of ${clock.label(toUtcSec(run.shown.body.as_of))}` : 'as of now',
            ].join(' · ')}
          />
          {metrics.map((metric) => (
            <div key={metric.label} className={metric.primary ? 'text-slate-100' : 'text-xs text-slate-400'}>
              {metric.label}:{' '}
              <span className={`font-mono ${metric.primary ? 'text-base text-sky-300' : 'text-slate-300'}`}>
                {metric.percent.toFixed(2)}%
              </span>
              {metric.move !== undefined && ` (${metric.move} in price)`}
            </div>
          ))}
          {metrics.length > 0
            ? <p className="text-xs text-slate-400">About two of three times, the price ends within this distance.</p>
            : <p className="text-slate-300">Volatility unavailable</p>}
        </div>
      )}
    </div>
  )
}
