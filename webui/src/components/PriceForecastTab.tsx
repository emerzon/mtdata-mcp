import { useMemo, useState } from 'react'
import { useForecast, useForecastMethods, useForecastSettings } from '../hooks/useForecast'
import type { ForecastPayload } from '../types'
import { forecastResultFeedback } from '../lib/compactForecast'
import {
  CI_ALPHA,
  HORIZON,
  LOOKBACK,
  forecastRequest,
  withMethodText,
  type ForecastSettings,
} from '../lib/forecastContracts'
import { DenoiseModal } from './DenoiseModal'
import { Field, NumberField, ParameterInputs } from './fields'
import { ModelsBrowser } from './ModelsBrowser'
import { ResultFeedbackPanel } from './ResultFeedbackPanel'

export function PriceForecastTab({
  symbol,
  timeframe,
  anchor,
  onResult,
  denoiseOpen,
  onDenoiseOpenChange,
}: {
  symbol: string
  timeframe: string
  anchor?: number
  onResult: (res: ForecastPayload | null) => void
  denoiseOpen: boolean
  onDenoiseOpenChange: (open: boolean) => void
}) {
  const { methods, error: methodsError } = useForecastMethods()
  const { settings, setSettings } = useForecastSettings(symbol, timeframe)
  const [showAdvanced, setShowAdvanced] = useState(false)
  const selectedMeta = useMemo(
    () => methods.find((method) => method.method === settings.method),
    [methods, settings.method]
  )
  const definitions = selectedMeta?.params ?? []
  const { run, isLoading, error, result } = useForecast(
    symbol,
    timeframe,
    settings,
    onResult,
    anchor,
    definitions
  )

  const change = (next: Partial<ForecastSettings>) => setSettings((previous) => ({ ...previous, ...next }))
  const { errors } = forecastRequest(settings, definitions)
  const invalid = Object.keys(errors).length > 0
  // A mistake in a hidden field would block both buttons without a word.
  const advanced = showAdvanced || Object.keys(errors).some((name) => name !== HORIZON.name)

  return (
    <div className="space-y-4">
      <Field
        label="Method"
        note={selectedMeta && !selectedMeta.available
          ? `Requires: ${selectedMeta.requires?.join(', ') || 'additional packages'}`
          : undefined}
      >
        {(control) => (
          <select {...control} value={settings.method} onChange={(event) => change({ method: event.target.value })}>
            {methods.map((method) => (
              <option key={method.method} value={method.method} disabled={!method.available}>
                {method.method}
                {!method.available ? ' (unavailable)' : ''}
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

      <button
        className="w-full text-left text-xs text-slate-400 hover:text-slate-300 flex items-center justify-between py-2 border-t border-slate-800"
        onClick={() => setShowAdvanced((value) => !value)}
        aria-expanded={advanced}
      >
        <span>Advanced Options</span>
        <span aria-hidden>{advanced ? '−' : '+'}</span>
      </button>

      {advanced && (
        <div className="space-y-3 pb-3 border-b border-slate-800">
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

          <div className="flex items-center justify-between">
            <span className="text-xs text-slate-400">
              Forecast Denoise: <span className="text-slate-300">{settings.denoise?.method || 'None'}</span>
            </span>
            <button className="text-xs text-sky-400 hover:text-sky-300" onClick={() => onDenoiseOpenChange(true)}>
              Configure
            </button>
          </div>

          <ModelsBrowser methodFilter={settings.method} compact />

          {definitions.length > 0 && (
            <div>
              <div className="text-xs text-slate-300 mb-2">Method Parameters</div>
              <ParameterInputs
                definitions={definitions}
                draft={settings.paramsByMethod[settings.method] ?? {}}
                onText={(name, text) =>
                  change({ paramsByMethod: withMethodText(settings.paramsByMethod, settings.method, name, text) })
                }
              />
            </div>
          )}
        </div>
      )}

      {error && (
        <div className="text-sm text-rose-400 bg-rose-950/50 border border-rose-800 rounded-lg px-3 py-2">
          {error}
        </div>
      )}

      {methodsError && (
        <div className="text-sm text-rose-400 bg-rose-950/50 border border-rose-800 rounded-lg px-3 py-2">
          Forecast methods: {methodsError}
        </div>
      )}

      {result && <ResultFeedbackPanel feedback={forecastResultFeedback(result)} />}

      <div className="flex gap-2">
        <button
          className="flex-1 bg-sky-600 hover:bg-sky-500 text-white text-sm font-medium py-2 rounded-lg disabled:opacity-50"
          onClick={() => run('full')}
          disabled={!symbol || !selectedMeta?.available || isLoading || invalid}
        >
          {isLoading ? 'Running...' : 'Full Forecast'}
        </button>
        <button
          className="flex-1 bg-slate-700 hover:bg-slate-600 text-white text-sm font-medium py-2 rounded-lg disabled:opacity-50"
          onClick={() => run('partial', anchor)}
          disabled={!symbol || !selectedMeta?.available || !anchor || isLoading || invalid}
        >
          From Anchor
        </button>
      </div>

      <DenoiseModal
        open={denoiseOpen}
        title="Forecast Denoising"
        value={settings.denoise}
        onClose={() => onDenoiseOpenChange(false)}
        onApply={(denoise) => {
          change({ denoise })
          onDenoiseOpenChange(false)
        }}
      />
    </div>
  )
}
