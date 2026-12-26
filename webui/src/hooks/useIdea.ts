import { useState } from 'react'
import { composeTradeIdea } from '../api/client'
import { COMMISSION, HORIZON } from '../lib/forecastContracts'
import { readValues } from '../lib/typedText'
import type { ParamDef } from '../types'
import { useRun } from './useRun'

const DISTANCE = { type: 'number', exclusiveMinimum: 0, exclusiveMaximum: 100 }

export const IDEA_FIELDS = {
  horizon: HORIZON,
  risk_pct: { name: 'risk_pct', type: 'number', required: true, exclusiveMinimum: 0, maximum: 100 },
  stop_loss_pct: { name: 'stop_loss_pct', ...DISTANCE },
  take_profit_pct: { name: 'take_profit_pct', ...DISTANCE },
  commission_bps_per_side: COMMISSION,
} satisfies Record<string, ParamDef>

const PRESET = {
  direction: 'auto' as 'auto' | 'long' | 'short',
  horizon: '12',
  risk_pct: '0.5',
  // Without them, one typical move over the horizon.
  stop_loss_pct: '',
  take_profit_pct: '',
  commission_bps_per_side: '',
}

/** The form for a trade idea, and the last idea for this chart. */
export function useIdea(chart: { symbol: string; timeframe: string }) {
  const [form, setForm] = useState(PRESET)
  const run = useRun('trade-ideas', composeTradeIdea, chart)
  const { values, errors } = readValues(form, Object.values(IDEA_FIELDS))
  const isValid = Object.keys(errors).length === 0
  return {
    form,
    change: (changes: Partial<typeof PRESET>) => setForm((previous) => ({ ...previous, ...changes })),
    isValid,
    shown: run.shown,
    isRunning: run.isRunning,
    error: run.error,
    clear: run.clear,
    compose: (symbol = chart.symbol) => {
      if (symbol && isValid) run.start({ symbol, timeframe: chart.timeframe, ...values })
    },
  }
}
