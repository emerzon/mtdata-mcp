import { useState } from 'react'
import { keepPreviousData, useQuery } from '@tanstack/react-query'
import { getErrorMessage } from '../api/client'

type ChartRequest = { symbol: string; timeframe?: string }

/** An answer, what it was asked for, and when. */
export type Shown<Body, Answer> = { body: Body; answer: Answer; at: number }

/**
 * A request that the user starts with a button. Its answer stays until the next one ends, also if its panel is
 * closed meanwhile. It belongs to one chart, and is there again when the user comes back to it.
 */
export function useRun<Body extends ChartRequest, Answer>(
  name: string,
  send: (body: Body, signal: AbortSignal) => Promise<Answer>,
  chart: ChartRequest
) {
  // The time belongs to the key: the same request gives another answer later.
  const [run, setRun] = useState<{ body: Body; startedAt: number; replaces: boolean } | null>(null)
  const query = useQuery({
    queryKey: [name, run],
    queryFn: async ({ signal }): Promise<Shown<Body, Answer>> => ({
      body: run!.body, answer: await send(run!.body, signal), at: Date.now(),
    }),
    enabled: run !== null,
    // Only what is shown right now, and not an answer that the user has removed.
    placeholderData: run?.replaces ? keepPreviousData : undefined,
    // Nobody but the user starts it again.
    staleTime: Infinity,
    retry: false,
    refetchOnWindowFocus: false,
    refetchOnReconnect: false,
  })
  const belongs = (request: Body | undefined) =>
    request?.symbol === chart.symbol && request.timeframe === chart.timeframe
  return {
    shown: belongs(query.data?.body) ? query.data : undefined,
    isRunning: belongs(run?.body) && query.isFetching,
    error: belongs(run?.body) && query.error ? getErrorMessage(query.error) : null,
    start: (body: Body) => setRun({ body, startedAt: Date.now(), replaces: query.data !== undefined }),
    clear: () => setRun(null),
  }
}
