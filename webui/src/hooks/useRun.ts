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
  const [body, setBody] = useState<Body | null>(null)
  const query = useQuery({
    queryKey: [name, body],
    queryFn: async ({ signal }): Promise<Shown<Body, Answer>> => ({ body: body!, answer: await send(body!, signal), at: Date.now() }),
    enabled: body !== null,
    placeholderData: body ? keepPreviousData : undefined,
    // Nobody but the user starts it again.
    staleTime: Infinity,
    retry: false,
    refetchOnWindowFocus: false,
    refetchOnReconnect: false,
  })
  const belongs = (request: Body | null | undefined) =>
    request?.symbol === chart.symbol && request.timeframe === chart.timeframe
  return {
    shown: belongs(query.data?.body) ? query.data : undefined,
    isRunning: belongs(body) && query.isFetching,
    error: belongs(body) && query.error ? getErrorMessage(query.error) : null,
    start: (next: Body) => {
      if (JSON.stringify(next) === JSON.stringify(body)) void query.refetch()
      else setBody(next)
    },
    clear: () => setBody(null),
  }
}
