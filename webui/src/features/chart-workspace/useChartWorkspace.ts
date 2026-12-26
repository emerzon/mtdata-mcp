import { useMemo, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { forecastPrice, getErrorMessage, getTick } from '../../api/client'
import { timeframeCatalogQuery } from '../../api/queries'
import { every } from '../../api/queryClient'
import { useChartSettings, type LevelName } from '../../hooks/useChartSettings'
import { useIdea } from '../../hooks/useIdea'
import { useLevels } from '../../hooks/useLevels'
import { useRun } from '../../hooks/useRun'
import { useStoredFilter } from '../../hooks/useStoredFilter'
import { barClock, knownZone } from '../../lib/barClock'
import { barNotes, chartWarnings, pauseNote } from '../../lib/chartMessages'
import { liveQuotePriceLines } from '../../lib/chartPriceLines'
import { forecastCheck, forecastCurves } from '../../lib/compactForecast'
import { priceDecimals } from '../../lib/decimals'
import {
  confluencePriceLines,
  exposurePriceLines,
  ideaPriceLines,
  pivotPriceLines,
  supportResistancePriceLines,
  volumeProfilePriceLines,
} from '../../lib/geometryOverlays'
import { resolveChartDenoiseFeedback } from '../../lib/historyFeedback'
import {
  buildIndicatorOverlays,
  buildIndicatorsQuery,
  filteredClosePoints,
  historyOhlcvForIndicators,
  missingIndicatorMessages,
  normalizeChartIndicators,
  type ChartIndicatorSelection,
} from '../../lib/indicatorSpec'
import { isRecord, loadJSON, loadText, loadTexts, saveJSON } from '../../lib/storage'
import { chartWorkspaceLivePollMs } from '../../lib/timeframes'
import type { ChartOverlay, DenoiseSpecUI, PriceLineSpec } from '../../types'
import { useBars } from './useBars'

const readFilter = (stored: unknown) => (isRecord(stored) ? (stored as DenoiseSpecUI) : undefined)

/** A setting that the browser keeps for each chart. */
function useChartSetting<T>(key: string, read: (stored: unknown) => T) {
  const [changed, setChanged] = useState<Record<string, T>>({})
  const value = useMemo(() => (key in changed ? changed[key] : read(loadJSON(key))), [changed, key, read])
  const change = (next: T) => {
    setChanged((previous) => ({ ...previous, [key]: next }))
    saveJSON(key, next)
  }
  return [value, change] as const
}

export function useChartWorkspace() {
  const [symbol, setSymbol] = useState(() => loadText('last_symbol'))
  const [settings, change] = useChartSettings()
  const { timeframe, timezoneMode, isLive, showBid, showAsk, showLast } = settings
  const [anchor, setAnchor] = useState<number | undefined>(undefined)

  const [storedFilter, setFilter] = useChartSetting(`chart_dn:${symbol}:${timeframe}`, readFilter)
  const { filter, isReady: filterIsReady, problem: filterProblem, refetch: reloadFilters } = useStoredFilter(storedFilter)
  const [indicators, setIndicators] = useChartSetting<ChartIndicatorSelection>(`chart_ti:${symbol}:${timeframe}`, normalizeChartIndicators)

  const { data: timeframeCatalog } = useQuery(timeframeCatalogQuery)
  const livePollMs = chartWorkspaceLivePollMs(timeframe, timeframeCatalog?.seconds)
  const { bars, finished, isComplete, newest, latest, loadOlder, isLoadingOlder, olderError, reload } = useBars(
    {
      symbol,
      timeframe,
      denoise: filter,
      indicators: buildIndicatorsQuery(indicators),
      ohlcv: historyOhlcvForIndicators(indicators),
    },
    { enabled: Boolean(symbol) && filterIsReady, live: isLive, pollMs: livePollMs }
  )
  const { data: tick, error: tickError } = useQuery({
    queryKey: ['tick', symbol],
    queryFn: ({ signal }) => getTick(symbol, signal),
    enabled: Boolean(symbol) && isLive,
    refetchInterval: every(livePollMs),
  })
  const quote = isLive ? tick : undefined
  const window = newest.data

  const levels = useLevels({ symbol, timeframe, settings, bar: finished.at(-1)?.time })
  const idea = useIdea({ symbol, timeframe })
  const forecast = useRun('forecast', forecastPrice, { symbol, timeframe })

  const decimals = useMemo(
    () => priceDecimals(window?.price_precision, bars.map((bar) => bar.close)),
    [bars, window?.price_precision]
  )
  const serverTimeZone = knownZone(window?.server_timezone, window?.server_utc_offset_seconds)
  const localTimeZone = Intl.DateTimeFormat().resolvedOptions().timeZone || 'UTC'
  const displayTimeZone = { utc: 'UTC', local: localTimeZone, server: serverTimeZone ?? 'UTC' }[timezoneMode]
  const clock = useMemo(
    () => barClock(timeframe, displayTimeZone, serverTimeZone ?? 'UTC'),
    [displayTimeZone, serverTimeZone, timeframe]
  )
  /** Dates of the broker's days, for levels that come from one. */
  const dayClock = useMemo(() => barClock('D1', displayTimeZone, serverTimeZone ?? 'UTC').label, [displayTimeZone, serverTimeZone])

  const denoiseFeedback = useMemo(
    () => resolveChartDenoiseFeedback(filter, window, isLive ? latest.data : undefined),
    [filter, isLive, latest.data, window]
  )
  const denoiseContext = useMemo(
    () => ({
      spec: filter,
      status: window?.denoise_status || (window?.denoise_applied === true ? 'applied' : undefined),
      added: window?.denoise_columns,
      overwritten: window?.denoise_overwrote_columns,
      indicatorInput: window?.indicator_input,
      indicatorSuffix: window?.indicator_column_suffix,
    }),
    [filter, window]
  )
  const shownForecast = forecast.shown?.answer
  const chartOverlays = useMemo((): ChartOverlay[] => [
    ...forecastCurves(shownForecast),
    ...buildIndicatorOverlays(bars, indicators, denoiseContext),
    {
      name: 'filtered close',
      points: filteredClosePoints(bars, denoiseContext),
      color: '#f59e0b',
      label: 'Close · filtered',
    },
  ], [bars, denoiseContext, indicators, shownForecast])

  const { pivots, supportResistance, confluence, volumeProfile, exposure } = levels
  const shownIdea = idea.shown?.answer
  const priceLines = useMemo((): PriceLineSpec[] => [
    ...liveQuotePriceLines(quote, { showBid, showAsk, showLast }),
    ...pivotPriceLines(pivots.data),
    ...supportResistancePriceLines(supportResistance.data),
    ...confluencePriceLines(confluence.data?.levels),
    ...volumeProfilePriceLines(volumeProfile.data),
    ...ideaPriceLines(shownIdea),
    ...exposurePriceLines(exposure.data?.positions, exposure.data?.pending),
  ], [
    confluence.data, exposure.data, pivots.data, quote, showAsk, showBid, showLast, shownIdea, supportResistance.data,
    volumeProfile.data,
  ])

  const live = isLive ? latest.data : undefined
  // Minutes count here, also on a daily chart.
  const moment = barClock('H1', displayTimeZone, 'UTC').label
  const pause = pauseNote({ window, live, quote }, moment)
  const linesAreHidden = (showBid || showAsk || showLast) && quote !== undefined && quote.usable_for_live_trading !== true
  const isMessage = (message: string | null | undefined | false): message is string => Boolean(message)

  const workspaceWarnings = [
    ...chartWarnings({ window, live, quote, others: [volumeProfile.data] }),
    denoiseFeedback.warning,
    linesAreHidden && !pause && 'Bid, Ask and Last are hidden until the quote can be used again.',
  ].filter(isMessage)
  const workspaceNotes = [
    pause,
    !isLive && 'Live is off, so the chart does not move. You can switch it on under Lines.',
  ].filter(isMessage)

  const updatedAt = Math.max(newest.dataUpdatedAt, latest.dataUpdatedAt)
  const failure = Math.max(newest.errorUpdatedAt, latest.errorUpdatedAt) > updatedAt
    ? newest.error ?? (isLive ? latest.error : null)
    : null
  const workspaceErrors = [
    filterProblem,
    failure && updatedAt > 0 && `No update since ${moment(updatedAt / 1000)}. ${getErrorMessage(failure)}`,
    // One cause, such as a closed terminal, makes all requests fail, and one line for it is enough.
    !failure && isLive && tickError && `Quote: ${getErrorMessage(tickError)}`,
    olderError && `Older bars: ${olderError}`,
    pivots.error && `Pivots: ${pivots.error}`,
    supportResistance.error && `Support/resistance: ${supportResistance.error}`,
    confluence.error && `Confluence: ${confluence.error}`,
    volumeProfile.error && `Volume profile: ${volumeProfile.error}`,
    exposure.error && `Exposure: ${exposure.error}`,
    timezoneMode === 'server' && window && !serverTimeZone
      && 'Exchange timezone unavailable; set MT5_SERVER_TZ, for example to America/New_York+7.',
    ...missingIndicatorMessages(indicators, window?.indicator_columns, bars, denoiseContext),
  ].filter(isMessage)

  return {
    symbol,
    ...settings,
    change,
    anchor,
    clock,
    dayClock,
    /** Forex and CFD brokers send no last trade. */
    hasLast: !tick || Boolean(tick.last),
    filter,
    indicators,
    bars,
    decimals,
    chartOverlays,
    priceLines,
    levels,
    forecast,
    forecastCheck: forecast.shown?.body.as_of ? forecastCheck(forecast.shown.answer, finished) : null,
    idea,
    denoiseFeedback,
    isLoading: newest.isFetching || isLoadingOlder,
    isLoadingOlder,
    isComplete,
    /** True until the first window of this chart has arrived or failed. */
    isInitialLoading: Boolean(symbol) && ((!filterIsReady && !filterProblem) || newest.isLoading),
    historyError: filterProblem ?? (newest.error ? getErrorMessage(newest.error) : null),
    workspaceErrors,
    workspaceWarnings,
    workspaceNotes,
    barNotes: barNotes(window),
    setAnchor,
    setFilter,
    setIndicators,
    loadOlder,
    reload: () => {
      if (filterIsReady) reload()
      else void reloadFilters()
    },
    toggleLevel: (name: LevelName) => change({ levels: { ...settings.levels, [name]: !settings.levels[name] } }),
    openSymbol: (next: string) => {
      if (next === symbol) return
      setSymbol(next)
      setAnchor(undefined)
      saveJSON('last_symbol', next)
      saveJSON('recent_symbols', [next, ...loadTexts('recent_symbols').filter((item) => item !== next)].slice(0, 10))
    },
    openTimeframe: (next: string) => {
      if (next === timeframe) return
      change({ timeframe: next })
      setAnchor(undefined)
    },
  }
}

export type ChartWorkspace = ReturnType<typeof useChartWorkspace>
