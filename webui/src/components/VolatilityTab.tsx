import { useEffect, useMemo, useRef, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { getVolatilityMethods, forecastVolatility, getErrorMessage } from '../api/client'
import type { VolatilityPayload } from '../types'
import {
  buildVolatilityRequest,
  volatilityProxyForMethod,
  volatilityResultMetrics,
} from '../lib/volatilityContracts'
import { HORIZON } from '../lib/forecastContracts'
import { formatDateTime } from '../lib/time'
import { createToolRunGate } from '../lib/toolRunState'
import { readText } from '../lib/typedText'
import { Field, NumberField } from './fields'

export function VolatilityTab({ symbol, timeframe, anchor }: { symbol: string; timeframe: string; anchor?: number }) {
  const { data: methods, error: methodsQueryError } = useQuery({
    queryKey: ['vol_methods'],
    queryFn: getVolatilityMethods,
  })

  const [method, setMethod] = useState('adaptive')
  const [horizonText, setHorizonText] = useState('12')
  const horizon = readText<number>(horizonText, HORIZON).value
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
    () => result ? volatilityResultMetrics(result) : [],
    [result]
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
      <Field label="Method">
        {(control) => (
          <select {...control} value={method} onChange={(event) => setMethod(event.target.value)}>
            {methods?.methods?.map((item) => (
              <option key={item.method} value={item.method} disabled={!item.available}>
                {item.method}
                {!item.available ? ' (unavailable)' : ''}
              </option>
            ))}
          </select>
        )}
      </Field>

      <div className={`grid gap-3 ${effectiveProxy ? 'grid-cols-2' : 'grid-cols-1'}`}>
        <NumberField label="Horizon" text={horizonText} rule={HORIZON} onText={setHorizonText} />
        {effectiveProxy && (
          <Field label="Proxy">
            {(control) => (
              <select {...control} value={effectiveProxy} onChange={(event) => setProxy(event.target.value)}>
                {(selectedMethod?.valid_proxies ?? []).map((value) => (
                  <option key={value} value={value}>{value.replace(/_/g, ' ')}</option>
                ))}
              </select>
            )}
          </Field>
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
        disabled={!symbol || !selectedMethod?.available || isLoading || horizon === undefined}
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
