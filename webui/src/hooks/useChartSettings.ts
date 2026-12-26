import { useEffect, useState } from 'react'
import { DEFAULT_PIVOT_METHOD, DEFAULT_SR_CONTROLS, type PivotMethod, type PivotPeriod } from '../lib/overlayParams'
import { loadSettings, saveSettings } from '../lib/storage'

export type TimezoneMode = 'utc' | 'local' | 'server'

const KEY = 'chart_settings'

/** What a new user sees. Another symbol keeps all of it. */
const PRESET = {
  timeframe: 'H1',
  timezoneMode: 'local' as TimezoneMode,
  isLive: true,
  showBid: false,
  showAsk: false,
  showLast: false,
  levels: { pivots: false, supportResistance: false, confluence: false, volumeProfile: false, exposure: false },
  pivotMethod: DEFAULT_PIVOT_METHOD as PivotMethod,
  pivotPeriod: 'auto' as PivotPeriod,
  srControls: DEFAULT_SR_CONTROLS,
}

export type ChartSettings = typeof PRESET
export type LevelName = keyof ChartSettings['levels']

/** The settings of the chart, which the browser keeps. */
export function useChartSettings() {
  const [settings, setSettings] = useState(() => loadSettings(KEY, PRESET))
  useEffect(() => saveSettings(KEY, PRESET, settings), [settings])
  const change = (changes: Partial<ChartSettings>) => setSettings((previous) => ({ ...previous, ...changes }))
  return [settings, change] as const
}
