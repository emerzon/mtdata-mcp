import { useState } from 'react'
import { changedForecastSettings, normalizeForecastSettings, type ForecastSettings } from '../lib/forecastContracts'
import { loadJSON, saveJSON } from '../lib/storage'

/** The form of the price forecast. The browser keeps for each chart what the user has changed. */
export function useForecastSettings(symbol: string, timeframe: string) {
  const [settings, setSettings] = useState(
    () => normalizeForecastSettings(loadJSON(`fc:${symbol}:${timeframe}`) ?? loadJSON(`fc2:${symbol}:${timeframe}`))
  )
  const change = (changes: Partial<ForecastSettings>) => {
    const next = { ...settings, ...changes }
    setSettings(next)
    saveJSON(`fc:${symbol}:${timeframe}`, changedForecastSettings(next))
  }
  return { settings, change }
}
