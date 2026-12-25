import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { getErrorMessage } from '../api/client'
import { forecastMethodsQuery } from '../api/queries'
import type { ChartWorkspace } from '../features/chart-workspace/useChartWorkspace'
import { useForecastSettings } from '../hooks/useForecastSettings'
import { useStoredFilter } from '../hooks/useStoredFilter'
import { forecastCurves, forecastResultFeedback } from '../lib/compactForecast'
import {
  CI_ALPHA,
  DEFAULT_FORECAST_SETTINGS,
  HORIZON,
  LOOKBACK,
  forecastRequest,
  withMethodText,
} from '../lib/forecastContracts'
import { formatDateTime, toUtcSec } from '../lib/time'
import { FilterSetting } from './DenoiseModal'
import { AdvancedOptions, Field, NumberField, ParameterInputs } from './fields'
import { ModelsBrowser } from './ModelsBrowser'
import { ErrorBox, ResultFeedbackPanel, ResultHeading } from './ResultFeedbackPanel'

export function PriceForecastTab({ workspace }: { workspace: ChartWorkspace }) {
  const { symbol, timeframe, anchor, clock, forecast } = workspace
  const { data: catalog, error: catalogError } = useQuery(forecastMethodsQuery)
  const methods = catalog?.methods ?? []
  const { settings: stored, change } = useForecastSettings(symbol, timeframe)
  // An update of the server can take a method away.
  const isGone = methods.length > 0 && !methods.some((item) => item.method === stored.method)
  const { filter, isReady, problem } = useStoredFilter(stored.denoise)
  const settings = { ...stored, denoise: filter, method: isGone ? DEFAULT_FORECAST_SETTINGS.method : stored.method }
  const selected = methods.find((item) => item.method === settings.method)
  const definitions = selected?.params ?? []
  const { body, errors } = forecastRequest(settings, definitions)
  const canRun = Boolean(symbol && selected?.available) && isReady && !forecast.isRunning && !Object.keys(errors).length

  const start = (asOf?: number) =>
    forecast.start({ symbol, timeframe, ...body, as_of: asOf === undefined ? undefined : formatDateTime(asOf) })
  const { shown } = forecast

  return (
    <div className="space-y-4">
      <Field
        label="Method"
        note={
          isGone
            ? `The server has no method '${stored.method}' any more, so ${settings.method} takes its place.`
            : selected && !selected.available
              ? `Requires: ${selected.requires.join(', ') || 'additional packages'}`
              : selected?.description
        }
      >
        {(control) => (
          <select {...control} value={settings.method} onChange={(event) => change({ method: event.target.value })}>
            {methods.map((item) => (
              <option key={item.method} value={item.method} disabled={!item.available}>
                {item.method}
                {!item.available ? ' (unavailable)' : ''}
              </option>
            ))}
          </select>
        )}
      </Field>

      <div className="grid grid-cols-2 gap-3">
        <NumberField label="Horizon" text={settings.horizon} rule={HORIZON} onText={(horizon) => change({ horizon })} />
        <Field label="Quantity">
          {(control) => (
            <select
              {...control}
              value={settings.quantity}
              onChange={(event) => change({ quantity: event.target.value as 'price' | 'return' })}
            >
              <option value="price">Price</option>
              <option value="return">Return</option>
            </select>
          )}
        </Field>
      </div>

      <AdvancedOptions hasErrors={Object.keys(errors).some((name) => name !== HORIZON.name) || problem !== null}>
        <div className="grid grid-cols-2 gap-3">
          <NumberField
            label="Lookback"
            text={settings.lookback}
            rule={LOOKBACK}
            placeholder="auto"
            onText={(lookback) => change({ lookback })}
          />
          <NumberField
            label="CI Alpha"
            note="0.1 gives a 90% range, 0 none."
            text={settings.ci_alpha}
            rule={CI_ALPHA}
            onText={(ci_alpha) => change({ ci_alpha })}
          />
        </div>
        <FilterSetting value={settings.denoise} onChange={(denoise) => change({ denoise })} />
        {problem && <ErrorBox>{problem}</ErrorBox>}
        <ModelsBrowser methodFilter={settings.method} compact />
        {definitions.length > 0 && (
          <>
            <div className="text-xs text-slate-300">Method Parameters</div>
            <ParameterInputs
              definitions={definitions}
              draft={settings.paramsByMethod[settings.method] ?? {}}
              onText={(name, text) =>
                change({ paramsByMethod: withMethodText(settings.paramsByMethod, settings.method, name, text) })
              }
            />
          </>
        )}
      </AdvancedOptions>

      {catalogError && <ErrorBox>Forecast methods: {getErrorMessage(catalogError)}</ErrorBox>}

      <div className="flex gap-2">
        <button type="button" className="btn flex-1" onClick={() => start()} disabled={!canRun}>
          {forecast.isRunning ? 'Running...' : 'Full Forecast'}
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

      {forecast.error && <ErrorBox>{forecast.error}</ErrorBox>}
      {shown && (
        <div className="space-y-2">
          <ResultHeading
            at={shown.at}
            settings={[
              shown.body.method,
              `${shown.body.horizon} bars`,
              shown.body.as_of && `from ${clock.label(toUtcSec(shown.body.as_of))}`,
            ].filter(Boolean).join(' · ')}
          />
          <ResultFeedbackPanel feedback={forecastResultFeedback(shown.answer)} />
          {workspace.forecastCheck && <p className="text-xs text-slate-300">{workspace.forecastCheck}</p>}
          {forecastCurves(shown.answer).length === 0 && <p className="text-xs text-amber-300">It has no prices to draw.</p>}
          <button type="button" className="text-xs text-sky-400 hover:text-sky-300" onClick={forecast.clear}>
            Remove from the chart
          </button>
        </div>
      )}
    </div>
  )
}
