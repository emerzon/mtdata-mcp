import { useQuery, type QueryKey } from '@tanstack/react-query'
import {
  getConfluence,
  getErrorMessage,
  getExposure,
  getPivots,
  getSupportResistance,
  getVolumeProfile,
} from '../api/client'
import { every, untilAnswered } from '../api/queryClient'
import { pivotTimeframe, readSrControls } from '../lib/overlayParams'
import type { ChartSettings } from './useChartSettings'

const EXPOSURE_POLL_MS = 15_000

type Options<Answer> = {
  name: string
  on: boolean
  params: { symbol: string }
  load: () => Promise<Answer>
  /** The newest finished bar. Once another one closes, the levels are read again. That can take a day. */
  bar?: number
  pollMs?: number
}

function useLevel<Answer>({ name, on, params, load, bar, pollMs }: Options<Answer>) {
  const isSameChart = (key?: QueryKey) => JSON.stringify(key?.[1]) === JSON.stringify(params)
  const { data, error, isPending, dataUpdatedAt } = useQuery({
    queryKey: [name, params, bar],
    queryFn: load,
    enabled: on && Boolean(params.symbol) && (bar !== undefined || pollMs !== undefined),
    refetchInterval: pollMs === undefined ? untilAnswered : every(pollMs),
    staleTime: pollMs ?? Infinity,
    // The levels before the new bar stay until the new ones arrive, but never those of other settings.
    placeholderData: (previous, query) => (isSameChart(query?.queryKey) ? previous : undefined),
  })
  return {
    on,
    data: on ? data : undefined,
    isLoading: on && isPending,
    error: on && error ? getErrorMessage(error) : null,
    updatedAt: on && dataUpdatedAt ? dataUpdatedAt : undefined,
  }
}

/** Everything that can be drawn as price lines. A switch stays on for other symbols, and after an empty answer. */
export function useLevels({ symbol, timeframe, settings, bar }: {
  symbol: string
  timeframe: string
  settings: ChartSettings
  bar?: number
}) {
  const { levels, pivotMethod, pivotPeriod, srControls } = settings
  const pivotParams = { symbol, timeframe: pivotTimeframe(pivotPeriod, timeframe), method: pivotMethod }
  const srParams = { symbol, timeframe, ...readSrControls(srControls).values }
  const profileParams = { symbol, timeframe }
  return {
    pivots: useLevel({ name: 'pivots', on: levels.pivots, params: pivotParams, load: () => getPivots(pivotParams), bar }),
    supportResistance: useLevel({
      name: 'support-resistance', on: levels.supportResistance, params: srParams, load: () => getSupportResistance(srParams), bar,
    }),
    confluence: useLevel({ name: 'confluence', on: levels.confluence, params: { symbol }, load: () => getConfluence({ symbol }), bar }),
    volumeProfile: useLevel({
      name: 'volume-profile', on: levels.volumeProfile, params: profileParams, load: () => getVolumeProfile(profileParams), bar,
    }),
    // Positions and orders change at any time.
    exposure: useLevel({
      name: 'exposure', on: levels.exposure, params: { symbol }, load: () => getExposure(symbol), pollMs: EXPOSURE_POLL_MS,
    }),
  }
}
