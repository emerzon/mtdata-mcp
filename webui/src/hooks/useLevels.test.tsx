// @vitest-environment jsdom
import { QueryClientProvider } from '@tanstack/react-query'
import { act, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { createQueryClient } from '../api/queryClient'
import { DEFAULT_SR_CONTROLS } from '../lib/overlayParams'
import { answers } from '../test/answers'
import { Failure, serve } from '../test/page'
import type { ChartSettings } from './useChartSettings'
import { useLevels } from './useLevels'

const settings: ChartSettings = {
  timeframe: 'D1', timezoneMode: 'utc', isLive: true, showBid: false, showAsk: false, showLast: false,
  levels: { pivots: true, supportResistance: false, confluence: false, volumeProfile: false, exposure: false },
  pivotMethod: 'classic', pivotPeriod: 'auto', srControls: DEFAULT_SR_CONTROLS,
}

describe('levels that could not be read', () => {
  beforeEach(() => { vi.useFakeTimers() })
  afterEach(() => { vi.useRealTimers() })

  it('are asked for again, although the next bar closes only tomorrow', async () => {
    let isUp = false
    const sent = serve({ pivots: () => (isUp ? answers.pivots : new Failure(503, { success: false, error: 'MT5 is away.' })) })
    const client = createQueryClient()
    const { result } = renderHook(() => useLevels({ symbol: 'EURUSD', timeframe: 'D1', settings, bar: 1 }), {
      wrapper: ({ children }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>,
    })
    const wait = (seconds: number) => act(() => vi.advanceTimersByTimeAsync(seconds * 1000))
    await wait(10)
    expect(result.current.pivots.error).toBe('MT5 is away.')
    isUp = true
    await wait(30)
    expect(result.current.pivots).toMatchObject({ error: null, data: answers.pivots })
    const { length } = sent
    await wait(300)
    expect(sent).toHaveLength(length)
  })
})
