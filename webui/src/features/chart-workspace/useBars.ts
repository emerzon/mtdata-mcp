import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { getErrorMessage, getHistory, type HistoryParams } from '../../api/client'
import { every } from '../../api/queryClient'
import { joinBars, mergeHistoryBars } from '../../lib/historyBars'
import { formatDateTime } from '../../lib/time'
import type { DenoiseSpecUI, HistoryBar, HistoryResponse } from '../../types'

/** Bars of one request. */
const WINDOW = 1000
const NO_BARS: HistoryBar[] = []
/** By default, each request starts again, and one that takes longer than the time between two updates would never end. */
const UNLESS_RUNNING = { cancelRefetch: false }
const OLDER = ['history-older']
const PAUSE_AFTER_FAILURE_MS = 5_000

/** What makes up a chart. With another one, everything loaded so far is void. */
export type ChartRequest = Pick<HistoryParams, 'symbol' | 'timeframe' | 'denoise' | 'indicators' | 'ohlcv'>

type Loaded = {
  chart: string
  bars: HistoryBar[]
  /** There are no older bars. */
  complete: boolean
}

/** The last finished bar and the forming one, or all if new bars also change the filtered values of old ones. */
function liveWindow(denoise?: DenoiseSpecUI): number {
  return denoise?.causality === 'zero_phase' ? WINDOW : 2
}

/** The bars of a chart: the newest ones, live updates, and older pages. */
export function useBars(request: ChartRequest, { enabled, live, pollMs }: { enabled: boolean; live: boolean; pollMs: number }) {
  const chart = JSON.stringify(request)
  const [loaded, setLoaded] = useState<Loaded>({ chart, bars: [], complete: false })
  const known = useMemo(() => (loaded.chart === chart ? loaded : { chart, bars: [], complete: false }), [chart, loaded])
  const knownRef = useRef(known)
  knownRef.current = known

  const update = useCallback((change: (previous: Loaded) => Partial<Loaded>) => {
    setLoaded((previous) => {
      const base = previous.chart === chart ? previous : { chart, bars: [], complete: false }
      return { ...base, ...change(base) }
    })
  }, [chart])

  const newest = useQuery({
    queryKey: ['history', request],
    queryFn: ({ signal }) => getHistory({ ...request, limit: WINDOW, include_incomplete: false }, signal),
    enabled,
  })
  const latest = useQuery({
    queryKey: ['history-live', request],
    queryFn: ({ signal }) =>
      getHistory({ ...request, limit: liveWindow(request.denoise), include_incomplete: true }, signal),
    enabled: enabled && live,
    refetchInterval: every(pollMs),
  })
  const queryClient = useQueryClient()
  const older = useMutation({
    mutationKey: OLDER,
    mutationFn: ({ end }: { chart: string; end: number }) =>
      // The server counts a bar until it closes, which the one before does when the first one opens.
      getHistory({ ...request, limit: WINDOW, end: formatDateTime(end) }),
    onSuccess: (answer, { chart: asked, end }) => setLoaded((previous) => {
      // After a long pause, the chart begins with a later bar meanwhile, which this page does not reach.
      if (previous.chart !== asked || previous.bars[0]?.time !== end) return previous
      return {
        ...previous,
        bars: mergeHistoryBars(answer.data, previous.bars),
        complete: answer.pagination?.has_more !== true,
      }
    }),
  })

  const { data: newestAnswer, dataUpdatedAt: newestAt, errorUpdatedAt: failedAt, isError, refetch } = newest
  const { data: latestAnswer, dataUpdatedAt: latestAt } = latest
  /** The last finished bar of the newest window, and the bar that was forming in the latest live answer. */
  const lastFinished = newestAnswer?.data.at(-1)?.time ?? -Infinity
  const formingAt = latestAnswer?.data[latestAnswer.forming_candle_index ?? -1]?.time
  // The window has this bar finished, so the live answer is older, although it can have arrived later.
  const isOutdated = formingAt !== undefined && formingAt <= lastFinished
  const takenRef = useRef<HistoryResponse>(undefined)
  useEffect(() => {
    const window = newestAnswer !== takenRef.current ? newestAnswer?.data : undefined
    takenRef.current = newestAnswer
    const updates = live && !isOutdated ? latestAnswer?.data : undefined

    const add = (bars: HistoryBar[]) => {
      const joined = window ? joinBars(bars, window) : bars
      const start = joined ?? window ?? bars
      const end = updates ? joinBars(start, updates) : start
      // After a pause that was longer than the window, older bars no longer join the new ones.
      return { bars: end ?? start, isNewStart: joined === null, hasHole: end === null }
    }
    if (window || updates) {
      update(({ bars, complete }) => {
        const next = add(bars)
        return { bars: next.bars, complete: complete && !next.isNewStart }
      })
    }
    // Updates had stopped for a while: the bars since then come with the next window, asked for once per update.
    if (latestAt >= newestAt && add(knownRef.current.bars).hasHole) void refetch(UNLESS_RUNNING)
  }, [isOutdated, latestAnswer, latestAt, live, newestAnswer, newestAt, refetch, update])

  useEffect(() => {
    if (live && isError && latestAt > failedAt) void refetch(UNLESS_RUNNING) // The server is back.
  }, [failedAt, isError, latestAt, live, refetch])

  const { mutate, isPending: isLoadingOlder, isError: hasFailed, submittedAt } = older
  /** The chart calls this with every move at its left edge, also several times before React has drawn the answer. */
  const loadOlder = useCallback(() => {
    const { bars, complete } = knownRef.current
    const isPausing = hasFailed && Date.now() - submittedAt < PAUSE_AFTER_FAILURE_MS
    if (!bars.length || complete || isPausing || queryClient.isMutating({ mutationKey: OLDER })) return
    mutate({ chart, end: bars[0].time })
  }, [chart, hasFailed, mutate, queryClient, submittedAt])

  const bars = known.bars.length ? known.bars : newestAnswer?.data ?? NO_BARS
  const finished = useMemo(
    () => (formingAt === undefined || isOutdated ? bars : bars.filter((bar) => bar.time !== formingAt)),
    [bars, formingAt, isOutdated]
  )

  return {
    bars,
    finished,
    isComplete: known.complete,
    newest,
    latest,
    loadOlder,
    isLoadingOlder,
    olderError: older.error && older.variables?.chart === chart ? getErrorMessage(older.error) : null,
    /** Drop the older pages, and ask for the newest bars again. */
    reload: () => {
      const start = newestAnswer?.data[0]?.time ?? -Infinity
      update(({ bars }) => ({ bars: bars.filter((bar) => bar.time >= start), complete: false }))
      older.reset()
      void refetch()
    },
  }
}
