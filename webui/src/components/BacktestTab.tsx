import { useEffect, useMemo, useRef, useState } from 'react'
import { getErrorMessage, runBacktest } from '../api/client'
import { useForecastMethods } from '../hooks/useForecast'
import type { BacktestResult, DenoiseSpecUI } from '../types'
import {
  backtestResultFeedback,
  backtestVerdict,
  directionEvidence,
  formatSignedPercent,
  type Evidence,
} from '../lib/compactForecast'
import {
  scopedBacktestParams,
  sharedBacktestParamDefs,
  updateMethodParameter,
  updateParameterValue,
} from '../lib/forecastContracts'
import { createToolRunGate } from '../lib/toolRunState'
import { DenoiseModal } from './DenoiseModal'
import { ParameterInputs } from './ParameterInputs'
import { ResultFeedbackPanel } from './ResultFeedbackPanel'

export function BacktestTab({
  symbol,
  timeframe,
  denoiseOpen,
  onDenoiseOpenChange,
}: {
  symbol: string
  timeframe: string
  denoiseOpen: boolean
  onDenoiseOpenChange: (open: boolean) => void
}) {
  const { methods, error: methodsError } = useForecastMethods()

  const [selectedMethods, setSelectedMethods] = useState<string[]>(['ensemble', 'theta', 'ses'])
  const [horizon, setHorizon] = useState(12)
  // Blank leaves the choice to the backtest.
  const [steps, setSteps] = useState<number | ''>('')
  const [spacing, setSpacing] = useState<number | ''>('')
  const [showAdvanced, setShowAdvanced] = useState(false)
  const [denoise, setDenoise] = useState<DenoiseSpecUI | undefined>()
  const [sharedParams, setSharedParams] = useState<Record<string, unknown>>({})
  const [paramsByMethod, setParamsByMethod] = useState<
    Record<string, Record<string, unknown>>
  >({})
  const [isLoading, setIsLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [result, setResult] = useState<BacktestResult | null>(null)
  const runGateRef = useRef(createToolRunGate())
  const scopedParams = useMemo(
    () => scopedBacktestParams(selectedMethods, methods, sharedParams, paramsByMethod),
    [methods, paramsByMethod, selectedMethods, sharedParams]
  )
  const requestContract = JSON.stringify({
    symbol,
    timeframe,
    selectedMethods,
    horizon,
    steps,
    spacing,
    denoise,
    scopedParams,
  })
  const requestContractRef = useRef(requestContract)
  requestContractRef.current = requestContract

  const availableMethods = useMemo(() => methods.filter((method) => method.available), [methods])
  const sharedParamDefs = useMemo(
    () => sharedBacktestParamDefs(selectedMethods, methods),
    [methods, selectedMethods]
  )
  const configuredMethodOverrides = Object.values(scopedParams.params_per_method ?? {})
    .reduce((total, values) => total + Object.keys(values).length, 0)

  useEffect(() => {
    runGateRef.current.invalidate()
    setIsLoading(false)
    setError(null)
    setResult(null)
    return () => runGateRef.current.invalidate()
  }, [requestContract])

  const toggleMethod = (method: string) => {
    setSelectedMethods((previous) =>
      previous.includes(method) ? previous.filter((item) => item !== method) : [...previous, method]
    )
  }

  const run = async () => {
    if (!symbol || !selectedMethods.length) return
    const runIdentity = runGateRef.current.begin(requestContract)
    setIsLoading(true)
    setError(null)
    setResult(null)
    try {
      const response = await runBacktest({
        symbol,
        timeframe,
        horizon,
        steps: steps === '' ? undefined : steps,
        spacing: spacing === '' ? undefined : spacing,
        methods: selectedMethods,
        denoise,
        ...scopedParams,
      })
      if (runGateRef.current.isCurrent(runIdentity, requestContractRef.current)) {
        setResult(response)
      }
    } catch (err) {
      if (runGateRef.current.isCurrent(runIdentity, requestContractRef.current)) {
        setError(getErrorMessage(err))
      }
    } finally {
      if (runGateRef.current.isCurrent(runIdentity, requestContractRef.current)) {
        setIsLoading(false)
      }
    }
  }

  return (
    <div className="space-y-4">
      <div className="grid grid-cols-3 gap-2">
        <div>
          <label className="text-xs text-slate-400 mb-1 block">Horizon</label>
          <input
            type="number"
            className="w-full bg-slate-800 text-slate-200 text-sm rounded-lg px-2 py-2 border border-slate-700"
            value={horizon}
            onChange={(event) => setHorizon(Number(event.target.value))}
            min={1}
          />
        </div>
        <div>
          <label className="text-xs text-slate-400 mb-1 block">Test points</label>
          <input
            type="number"
            className="w-full bg-slate-800 text-slate-200 text-sm rounded-lg px-2 py-2 border border-slate-700"
            value={steps}
            onChange={(event) =>
              setSteps(event.target.value === '' ? '' : Number(event.target.value))
            }
            min={1}
            max={200}
            placeholder="Auto"
            title="Past points in time to forecast from. Results from fewer than 50 are mostly luck."
          />
        </div>
        <div>
          <label className="text-xs text-slate-400 mb-1 block">Spacing</label>
          <input
            type="number"
            className="w-full bg-slate-800 text-slate-200 text-sm rounded-lg px-2 py-2 border border-slate-700"
            value={spacing}
            onChange={(event) =>
              setSpacing(event.target.value === '' ? '' : Number(event.target.value))
            }
            min={1}
            placeholder="Auto"
            title="Bars from one test point to the next, at least the horizon."
          />
        </div>
      </div>

      <div>
        <div className="text-xs text-slate-400 mb-2">Methods to compare</div>
        <div className="flex flex-wrap gap-1">
          {availableMethods.map((method) => (
            <button
              key={method.method}
              className={`px-2 py-1 text-xs rounded ${
                selectedMethods.includes(method.method)
                  ? 'bg-sky-600 text-white'
                  : 'bg-slate-800 text-slate-400 hover:bg-slate-700'
              }`}
              onClick={() => toggleMethod(method.method)}
            >
              {method.method}
            </button>
          ))}
        </div>
      </div>

      <button
        type="button"
        className="w-full text-left text-xs text-slate-400 hover:text-slate-300 flex items-center justify-between py-2 border-t border-slate-800"
        onClick={() => setShowAdvanced((value) => !value)}
      >
        <span>Advanced Options</span>
        <span>{showAdvanced ? '−' : '+'}</span>
      </button>

      <div className="space-y-1 rounded-lg border border-slate-800 bg-slate-900/40 px-3 py-2 text-xs text-slate-400">
        <div>
          Request configuration · {Object.keys(scopedParams.params ?? {}).length} shared ·{' '}
          {configuredMethodOverrides} override(s)
        </div>
        <div className="break-all font-mono text-[10px] text-slate-300">
          denoise={denoise ? JSON.stringify(denoise) : 'off'}
        </div>
        <div className="break-all font-mono text-[10px] text-slate-300">
          params={JSON.stringify(scopedParams.params ?? {})}
        </div>
        <div className="break-all font-mono text-[10px] text-slate-300">
          params_per_method={JSON.stringify(scopedParams.params_per_method ?? {})}
        </div>
      </div>

      {showAdvanced && (
        <div className="space-y-4 pb-3 border-b border-slate-800">
          <div className="flex items-center justify-between">
            <span className="text-xs text-slate-400">
              Backtest Denoise: <span className="text-slate-300">{denoise?.method || 'None'}</span>
            </span>
            <button
              type="button"
              className="text-xs text-sky-400 hover:text-sky-300"
              onClick={() => onDenoiseOpenChange(true)}
            >
              Configure
            </button>
          </div>

          <div>
            <div className="text-xs text-slate-300 mb-1">Shared Parameters</div>
            <p className="text-xs text-slate-500 mb-2">
              Applied to every selected method. Per-method values below take precedence.
            </p>
            {sharedParamDefs.length ? (
              <ParameterInputs
                definitions={sharedParamDefs}
                values={sharedParams}
                onChange={(definition, rawValue) =>
                  setSharedParams((previous) =>
                    updateParameterValue(
                      previous,
                      definition.name,
                      rawValue,
                      definition.type
                    )
                  )
                }
              />
            ) : (
              <p className="text-xs text-slate-500">
                No parameter is supported by every selected method.
              </p>
            )}
          </div>

          <div className="space-y-3">
            <div className="text-xs text-slate-300">Per-method Parameters</div>
            {selectedMethods.map((methodName) => {
              const method = methods.find((item) => item.method === methodName)
              if (!method?.params.length) return null
              return (
                <div key={methodName} className="rounded-lg border border-slate-800 p-2">
                  <div className="text-xs font-medium text-slate-300 mb-2">{methodName}</div>
                  <ParameterInputs
                    definitions={method.params}
                    values={paramsByMethod[methodName] ?? {}}
                    onChange={(definition, rawValue) =>
                      setParamsByMethod((previous) =>
                        updateMethodParameter(
                          previous,
                          methodName,
                          definition.name,
                          rawValue,
                          definition.type
                        )
                      )
                    }
                  />
                </div>
              )
            })}
            {!selectedMethods.some(
              (methodName) => methods.find((item) => item.method === methodName)?.params.length
            ) && <p className="text-xs text-slate-500">Selected methods have no parameters.</p>}
          </div>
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

      <button
        className="w-full bg-sky-600 hover:bg-sky-500 text-white text-sm font-medium py-2 rounded-lg disabled:opacity-50"
        onClick={run}
        disabled={!symbol || !selectedMethods.length || isLoading}
      >
        {isLoading ? 'Running Backtest...' : 'Run Backtest'}
      </button>

      {result && <ResultFeedbackPanel feedback={backtestResultFeedback(result)} />}

      {result && <BacktestTable result={result} />}

      <DenoiseModal
        open={denoiseOpen}
        title="Backtest Denoising"
        value={denoise}
        onClose={() => onDenoiseOpenChange(false)}
        onApply={(value) => {
          setDenoise(value)
          onDenoiseOpenChange(false)
        }}
      />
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
                  {verdict && <div className="text-[10px] text-slate-500">{verdict}</div>}
                  {row.error && (
                    <div className="max-w-48 truncate text-[10px] text-rose-300" title={row.error}>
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
      <p className="px-2 py-2 text-[10px] text-slate-500">
        {result.benchmark && `Error is compared with this forecast: ${result.benchmark.meaning} `}
        Direction is right 50% of the time by chance; it is coloured only if chance does not explain it. Per
        trade is the average result after trading costs.
      </p>
    </div>
  )
}
