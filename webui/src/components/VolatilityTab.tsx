import { useEffect, useMemo, useRef, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { getVolatilityMethods, forecastVolatility, getErrorMessage } from '../api/client'
import type { VolatilityPayload } from '../types'
import {
  buildVolatilityRequest,
  volatilityProxyForMethod,
  volatilityResultMetrics,
} from '../lib/volatilityContracts'
import { formatDateTime } from '../lib/time'
import { createToolRunGate } from '../lib/toolRunState'

export function VolatilityTab({ symbol, timeframe, anchor }: { symbol: string; timeframe: string; anchor?: number }) {
  const { data: methods, error: methodsQueryError } = useQuery({
    queryKey: ['vol_methods'],
    queryFn: getVolatilityMethods,
  })

  const [method, setMethod] = useState('adaptive')
  const [horizon, setHorizon] = useState(12)
  const [proxy, setProxy] = useState('')
  const [isLoading, setIsLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [result, setResult] = useState<VolatilityPayload | null>(null)
  const runGateRef = useRef(createToolRunGate())
  const selectedMethod = useMemo(
    () => methods?.methods?.find((item) => item.method === method),
    [method, methods?.methods]
  )
  const effectiveProxy = volatilityProxyForMethod(selectedMethod, proxy)
  const requestBody = buildVolatilityRequest({
    symbol,
    timeframe,
    method,
    horizon,
    proxy,
    asOf: anchor ? formatDateTime(anchor) : undefined,
    methodInfo: selectedMethod,
  })
  const requestContract = JSON.stringify(requestBody)
  const requestContractRef = useRef(requestContract)
  requestContractRef.current = requestContract
  const resultMetrics = useMemo(
    () => result ? volatilityResultMetrics(result, horizon) : [],
    [horizon, result]
  )

  useEffect(() => {
    runGateRef.current.invalidate()
    setIsLoading(false)
    setError(null)
    setResult(null)
    return () => runGateRef.current.invalidate()
  }, [requestContract])

  const run = async () => {
    if (!symbol) return
    const runIdentity = runGateRef.current.begin(requestContract)
    setIsLoading(true)
    setError(null)
    setResult(null)
    try {
      const response = await forecastVolatility(requestBody)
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
      <div>
        <label className="text-xs text-slate-400 mb-1 block">Method</label>
        <select
          className="w-full bg-slate-800 text-slate-200 text-sm rounded-lg px-3 py-2 border border-slate-700"
          value={method}
          onChange={(event) => setMethod(event.target.value)}
        >
          {methods?.methods?.map((item) => (
            <option key={item.method} value={item.method} disabled={!item.available}>
              {item.method}
              {!item.available ? ' (unavailable)' : ''}
            </option>
          ))}
        </select>
      </div>

      <div className={`grid gap-3 ${effectiveProxy ? 'grid-cols-2' : 'grid-cols-1'}`}>
        <div>
          <label className="text-xs text-slate-400 mb-1 block">Horizon</label>
          <input
            type="number"
            className="w-full bg-slate-800 text-slate-200 text-sm rounded-lg px-3 py-2 border border-slate-700"
            value={horizon}
            onChange={(event) => setHorizon(Number(event.target.value))}
            min={1}
          />
        </div>
        {effectiveProxy && (
          <div>
            <label className="text-xs text-slate-400 mb-1 block">Proxy</label>
            <select
              className="w-full bg-slate-800 text-slate-200 text-sm rounded-lg px-3 py-2 border border-slate-700"
              value={effectiveProxy}
              onChange={(event) => setProxy(event.target.value)}
            >
              {(selectedMethod?.valid_proxies ?? []).map((value) => (
                <option key={value} value={value}>{value.replace(/_/g, ' ')}</option>
              ))}
            </select>
          </div>
        )}
      </div>

      {error && (
        <div className="text-sm text-rose-400 bg-rose-950/50 border border-rose-800 rounded-lg px-3 py-2">
          {error}
        </div>
      )}

      {methodsQueryError && (
        <div className="text-sm text-rose-400 bg-rose-950/50 border border-rose-800 rounded-lg px-3 py-2">
          Volatility methods: {getErrorMessage(methodsQueryError)}
        </div>
      )}

      <button
        className="w-full bg-sky-600 hover:bg-sky-500 text-white text-sm font-medium py-2 rounded-lg disabled:opacity-50"
        onClick={run}
        disabled={!symbol || !selectedMethod?.available || isLoading}
      >
        {isLoading ? 'Running...' : 'Run Volatility Forecast'}
      </button>

      {result && (
        <div className="bg-slate-800/50 rounded-lg p-3 text-sm space-y-2">
          <div className="text-slate-400 text-xs mb-2">Result</div>
          {resultMetrics.map((metric) => (
            <div key={metric.label} className={metric.primary ? 'text-slate-100' : 'text-slate-400 text-xs'}>
              {metric.label}:{' '}
              <span className={`font-mono ${metric.primary ? 'text-sky-300 text-base' : 'text-slate-300'}`}>
                {metric.percent.toFixed(2)}%
              </span>
              {metric.move !== undefined && ` (${metric.move} in price)`}
            </div>
          ))}
          {!resultMetrics.length && <div className="text-slate-400">Volatility unavailable</div>}
        </div>
      )}
    </div>
  )
}
