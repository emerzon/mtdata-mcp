// @vitest-environment jsdom
import { QueryObserver } from '@tanstack/react-query'
import { AxiosError } from 'axios'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { createQueryClient, every } from './queryClient'

const failure = (status?: number) => {
  const response = status === undefined ? undefined : { status, data: {}, statusText: '', headers: {}, config: {} as never }
  return new AxiosError('failed', undefined, undefined, undefined, response)
}

describe('failed requests', () => {
  beforeEach(() => { vi.useFakeTimers() })
  afterEach(() => { vi.useRealTimers() })

  /** How often a request is sent within a minute that is asked again every 5 s. */
  async function requestsInAMinute(error: Error) {
    const queryFn = vi.fn(() => Promise.reject(error))
    const stop = new QueryObserver(createQueryClient(), { queryKey: ['x'], queryFn, refetchInterval: every(5_000) }).subscribe(() => {})
    await vi.advanceTimersByTimeAsync(100)
    const atOnce = queryFn.mock.calls.length
    await vi.advanceTimersByTimeAsync(59_000)
    stop()
    return { atOnce, inAMinute: queryFn.mock.calls.length }
  }

  it('are sent again soon if the server may be back', async () => {
    for (const error of [failure(503), failure()]) expect((await requestsInAMinute(error)).inAMinute).toBeGreaterThan(15)
  })

  it('are sent again after 30 s if the server refused them, and no more often', async () => {
    for (const status of [400, 404, 422]) expect(await requestsInAMinute(failure(status))).toEqual({ atOnce: 1, inAMinute: 2 })
  })

  it('go out although the browser reports no network, because the server can run on this computer', async () => {
    const { queries, mutations } = createQueryClient().getDefaultOptions()
    expect([queries?.networkMode, mutations?.networkMode]).toEqual(['always', 'always'])
  })
})
