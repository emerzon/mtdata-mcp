import { useMemo, useState } from 'react'
import { useForecast, useForecastMethods, useForecastSettings } from '../hooks/useForecast'
import type { ForecastPayload } from '../types'
import { forecastResultFeedback } from '../lib/compactForecast'
import { updateMethodParameter } from '../lib/forecastContracts'
import { DenoiseModal } from './DenoiseModal'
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
  const { run, isLoading, error, result } = useForecast(
    symbol,
    timeframe,
    settings,
    onResult,
    anchor,
    selectedMeta?.params ?? []
  )

  return (
    <div className="space-y-4">
      <div>
        <label className="text-xs text-slate-400 mb-1 block">Method</label>
        <select
          className="w-full bg-slate-800 text-slate-200 text-sm rounded-lg px-3 py-2 border border-slate-700"
          value={settings.method}
          onChange={(event) =>
            setSettings((previous) => ({
              ...previous,
              method: event.target.value,
            }))
          }
        >
          {methods.map((method) => (
            <option key={method.method} value={method.method} disabled={!method.available}>
              {method.method}
              {!method.available ? ' (unavailable)' : ''}
            </option>
          ))}
        </select>
        {selectedMeta && !selectedMeta.available && (
          <p className="text-xs text-amber-400 mt-1">
            Requires: {selectedMeta.requires?.join(', ') || 'additional dependencies'}
          </p>
        )}
      </div>

      <div className="grid grid-cols-2 gap-3">
        <div>
          <label className="text-xs text-slate-400 mb-1 block">Horizon</label>
          <input
            type="number"
            className="w-full bg-slate-800 text-slate-200 text-sm rounded-lg px-3 py-2 border border-slate-700"
            value={settings.horizon}
            onChange={(event) =>
              setSettings((previous) => ({
                ...previous,
                horizon: Number(event.target.value),
              }))
            }
            min={1}
          />
        </div>
        <div>
          <label className="text-xs text-slate-400 mb-1 block">Quantity</label>
          <select
            className="w-full bg-slate-800 text-slate-200 text-sm rounded-lg px-3 py-2 border border-slate-700"
            value={settings.quantity}
            onChange={(event) =>
              setSettings((previous) => ({
                ...previous,
                quantity: event.target.value as 'price' | 'return',
              }))
            }
          >
            <option value="price">Price</option>
            <option value="return">Return</option>
          </select>
        </div>
      </div>

      <button
        className="w-full text-left text-xs text-slate-400 hover:text-slate-300 flex items-center justify-between py-2 border-t border-slate-800"
        onClick={() => setShowAdvanced((value) => !value)}
      >
        <span>Advanced Options</span>
        <span>{showAdvanced ? '−' : '+'}</span>
      </button>

      {showAdvanced && (
        <div className="space-y-3 pb-3 border-b border-slate-800">
          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="text-xs text-slate-400 mb-1 block">Lookback</label>
              <input
                type="number"
                className="w-full bg-slate-800 text-slate-200 text-sm rounded-lg px-3 py-2 border border-slate-700"
                value={settings.lookback}
                onChange={(event) =>
                  setSettings((previous) => ({
                    ...previous,
                    lookback: event.target.value === '' ? '' : Number(event.target.value),
                  }))
                }
                placeholder="auto"
                min={50}
              />
            </div>
            <div>
              <label className="text-xs text-slate-400 mb-1 block">CI Alpha</label>
              <input
                type="number"
                className="w-full bg-slate-800 text-slate-200 text-sm rounded-lg px-3 py-2 border border-slate-700"
                value={settings.ci_alpha}
                onChange={(event) =>
                  setSettings((previous) => ({
                    ...previous,
                    ci_alpha: Number(event.target.value),
                  }))
                }
                step={0.01}
                min={0}
                max={0.5}
              />
            </div>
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

          {selectedMeta?.params && selectedMeta.params.length > 0 && (
            <div>
              <div className="text-xs text-slate-400 mb-2">Method Parameters</div>
              <div className="grid grid-cols-2 gap-2">
                {selectedMeta.params.map((param) => (
                  <div key={param.name}>
                    <label className="text-xs text-slate-500 mb-0.5 block">{param.name}</label>
                    <input
                      className="w-full bg-slate-800 text-slate-200 text-xs rounded px-2 py-1.5 border border-slate-700"
                      value={String(settings.paramsByMethod[settings.method]?.[param.name] ?? '')}
                      onChange={(event) =>
                        setSettings((previous) => ({
                          ...previous,
                          paramsByMethod: updateMethodParameter(
                            previous.paramsByMethod,
                            previous.method,
                            param.name,
                            event.target.value,
                            param.type
                          ),
                        }))
                      }
                      placeholder={String(param.default ?? '')}
                    />
                  </div>
                ))}
              </div>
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
          disabled={!symbol || !selectedMeta?.available || isLoading}
        >
          {isLoading ? 'Running...' : 'Full Forecast'}
        </button>
        <button
          className="flex-1 bg-slate-700 hover:bg-slate-600 text-white text-sm font-medium py-2 rounded-lg disabled:opacity-50"
          onClick={() => run('partial', anchor)}
          disabled={!symbol || !selectedMeta?.available || !anchor || isLoading}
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
          setSettings((previous) => ({
            ...previous,
            denoise,
          }))
          onDenoiseOpenChange(false)
        }}
      />
    </div>
  )
}
