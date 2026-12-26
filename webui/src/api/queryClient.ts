import { QueryClient, type Query } from '@tanstack/react-query'
import axios from 'axios'

/** The server has understood the request and refused it, so the same request will not do better at once. */
export function isRefusal(error: unknown): boolean {
  const status = axios.isAxiosError(error) ? error.response?.status : undefined
  return status !== undefined && status >= 400 && status < 500
}

const PAUSE_MS = 30_000
type AnyQuery = Query<any, any, any, any>

/** Ask again every so many milliseconds, and more rarely while the server refuses. The reason can pass. */
export function every(milliseconds: number) {
  return (query: AnyQuery) => (isRefusal(query.state.error) ? Math.max(milliseconds, PAUSE_MS) : milliseconds)
}

/** Ask again only as long as there is no answer. */
export const untilAnswered = (query: AnyQuery) => (query.state.error ? PAUSE_MS : false)

export function createQueryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      queries: {
        retry: (failures, error) => failures < 2 && !isRefusal(error),
        // The server usually runs on this computer, which it reaches without any network.
        networkMode: 'always',
      },
      mutations: { networkMode: 'always' },
    },
  })
}
