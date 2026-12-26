// @vitest-environment jsdom
import { focusManager, QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, renderHook, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { Failure, serve, sentTo, type SentRequest } from '../../test/page'
import type { HistoryBar } from '../../types'
import { useBars, type ChartRequest } from './useBars'

const HOUR = 3600
const POLL_MS = 15
/** A finished bar closes at the number of its hour. While it forms, its close is 0.5 higher. */
const bar = (hour: number, close = hour): HistoryBar => ({ time: hour * HOUR, open: hour, high: close, low: hour, close })
const hours = (bars: HistoryBar[]) => bars.map((item) => item.time / HOUR)
const range = (from: number, to: number) => Array.from({ length: to - from }, (_, index) => from + index)

/** A market with one bar per hour since hour 0, at the hour `now`. The page gets `window` bars at a time. */
function openChart({ now = 2000, window = 10, live = true, isUp = true, request = {} as Partial<ChartRequest> } = {}) {
  /** `delay` can hold back an answer that the server has given already. */
  const market = { now, isUp, delay: (_params: SentRequest['params']): Promise<void> | void => {} }
  const sent = serve({
    history: async ({ params }: SentRequest) => {
      if (!market.isUp) return new Failure(503, { success: false, error: 'MT5 is not connected.' })
      const end = params.end ? Date.parse(`${String(params.end).replace(' ', 'T')}Z`) / 1000 / HOUR : market.now
      const finished = range(Math.max(0, Math.floor(end) - (params.limit === 2 ? 1 : window)), Math.floor(end)).map((hour) => bar(hour))
      const answer = params.include_incomplete
        ? { data: [...finished, bar(market.now, market.now + 0.5)], forming_candle_index: finished.length }
        : { data: finished, pagination: params.end && finished[0]?.time > 0 ? { has_more: true } : undefined }
      await market.delay(params)
      return answer
    },
  })
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const chart = (symbol: string) => ({ symbol, timeframe: 'H1', ...request })
  const { result, rerender } = renderHook(
    (props: { symbol: string; live: boolean }) => useBars(chart(props.symbol), { enabled: true, live: props.live, pollMs: POLL_MS }),
    {
      initialProps: { symbol: 'EURUSD', live },
      wrapper: ({ children }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>,
    }
  )
  const bars = () => result.current.bars
  const windows = () => sentTo(sent, 'history').filter((params) => !params.include_incomplete && !params.end)
  /** Wait until the page shows these hours, the last of which is still forming. */
  const shows = (from: number, forming: number) => waitFor(() => {
    expect(hours(bars())).toEqual(range(from, forming + 1))
    expect(bars().slice(0, -1).map((item) => item.close)).toEqual(range(from, forming))
    expect(bars().at(-1)!.close).toBe(forming + 0.5)
  })
  return { market, sent, result, rerender, bars, windows, shows }
}

afterEach(() => focusManager.setFocused(undefined))

describe('bars after a pause of the updates', () => {
  it('replaces the bar that was forming when the page went to the background', async () => {
    const { market, shows } = openChart()
    await shows(1990, 2000)
    act(() => focusManager.setFocused(false))
    market.now = 2003
    act(() => focusManager.setFocused(true))
    await shows(1990, 2003)
  })

  it('asks for the bars that it missed while the server was away', async () => {
    const { market, shows, windows, result } = openChart()
    await shows(1990, 2000)
    market.isUp = false
    await waitFor(() => expect(result.current.latest.isError).toBe(true))
    expect(hours(result.current.bars)).toHaveLength(11)
    market.now = 2003
    market.isUp = true
    await shows(1990, 2003)
    expect(windows()).toHaveLength(2)
  })

  it('keeps older pages that still join, and drops them after a pause that was longer than the window', async () => {
    const { market, shows, result } = openChart()
    await shows(1990, 2000)
    act(() => result.current.loadOlder())
    await shows(1980, 2000)
    act(() => focusManager.setFocused(false))
    market.now = 2005
    act(() => focusManager.setFocused(true))
    await shows(1980, 2005)
    act(() => focusManager.setFocused(false))
    market.now = 2100
    act(() => focusManager.setFocused(true))
    await shows(2090, 2100)
  })

  it('ignores a live answer from before the pause that comes after the newest window', async () => {
    const { market, shows, bars } = openChart()
    await shows(1990, 2000)
    let release = () => {}
    market.delay = (params) => (params.include_incomplete ? new Promise((resolve) => { release = resolve }) : undefined)
    await waitFor(() => expect(release.length).toBe(1)) // The live answer of 2000 is on its way.
    market.delay = () => new Promise((resolve) => setTimeout(resolve, 10))
    market.now = 2003
    act(() => focusManager.setFocused(false))
    act(() => focusManager.setFocused(true))
    await waitFor(() => expect(hours(bars()).at(-1)).toBe(2002))
    const drawn: HistoryBar[] = []
    act(() => release())
    await waitFor(() => { drawn.push(...bars().slice(0, -1)); expect(hours(bars()).at(-1)).toBe(2003) })
    expect(drawn.filter((item) => item.close !== item.time / HOUR)).toEqual([])
    await shows(1990, 2003)
  })

  it('does not bring back an unfinished bar when Live is switched on again', async () => {
    const { market, shows, rerender, bars } = openChart()
    await shows(1990, 2000)
    rerender({ symbol: 'EURUSD', live: false })
    market.now = 2003
    act(() => focusManager.setFocused(false))
    act(() => focusManager.setFocused(true))
    await waitFor(() => expect(hours(bars()).at(-1)).toBe(2002))
    rerender({ symbol: 'EURUSD', live: true })
    expect(bars().map((item) => item.close)).toEqual(range(1990, 2003))
    await shows(1990, 2003)
  })

  it('loads the window again once the server is back after a failed start', async () => {
    const { market, shows, result } = openChart({ isUp: false })
    await waitFor(() => expect(result.current.newest.isError).toBe(true))
    market.isUp = true
    await shows(1990, 2000)
  })
})

describe('older pages', () => {
  it('join without a missing bar, until there are none', async () => {
    const { shows, result, sent } = openChart({ now: 25 })
    await shows(15, 25)
    act(() => { for (let i = 0; i < 3; i += 1) result.current.loadOlder() }) // as while the chart is dragged
    await shows(5, 25)
    expect(result.current.isComplete).toBe(false)
    act(() => result.current.loadOlder())
    await shows(0, 25)
    expect(result.current.isComplete).toBe(true)
    const pages = () => sentTo(sent, 'history').filter((params) => params.end)
    expect(pages().map((params) => params.end)).toEqual(['1970-01-01 15:00:00', '1970-01-01 05:00:00'])
    act(() => result.current.loadOlder())
    expect(pages()).toHaveLength(2)
  })

  it('are not asked for with every move of the mouse after a failure', async () => {
    const { market, result, sent } = openChart({ live: false })
    await waitFor(() => expect(hours(result.current.bars)).toEqual(range(1990, 2000)))
    const pages = () => sentTo(sent, 'history').filter((params) => params.end)
    market.isUp = false
    act(() => result.current.loadOlder())
    await waitFor(() => expect(result.current.olderError).toBe('MT5 is not connected.'))
    await act(async () => {
      result.current.loadOlder()
      await new Promise((resolve) => setTimeout(resolve, 30))
    })
    expect(pages()).toHaveLength(1)
    market.isUp = true
    const later = Date.now() + 6_000
    vi.spyOn(Date, 'now').mockReturnValue(later)
    act(() => result.current.loadOlder())
    await waitFor(() => expect(hours(result.current.bars)).toEqual(range(1980, 2000)))
    vi.restoreAllMocks()
  })

  it('are left out if the chart has begun with later bars meanwhile', async () => {
    const { market, shows, result } = openChart()
    await shows(1990, 2000)
    let release = () => {}
    market.delay = (params) => (params.end ? new Promise((resolve) => { release = resolve }) : undefined)
    act(() => result.current.loadOlder())
    act(() => focusManager.setFocused(false))
    market.now = 2100
    act(() => focusManager.setFocused(true))
    await shows(2090, 2100)
    act(() => release())
    await waitFor(() => expect(result.current.isLoadingOlder).toBe(false))
    await shows(2090, 2100)
    market.delay = () => {}
    act(() => result.current.loadOlder())
    await shows(2080, 2100)
  })

  it('belong to one chart', async () => {
    const { shows, result, rerender } = openChart()
    await shows(1990, 2000)
    act(() => result.current.loadOlder())
    rerender({ symbol: 'USDJPY', live: true })
    await shows(1990, 2000)
    rerender({ symbol: 'EURUSD', live: true })
    await shows(1990, 2000)
  })

  it('go when the chart is loaded anew, and all newer bars stay, also if the server is away', async () => {
    const { market, shows, result } = openChart()
    await shows(1990, 2000)
    act(() => result.current.loadOlder())
    await shows(1980, 2000)
    market.now = 2001
    await shows(1980, 2001)
    market.isUp = false
    act(() => result.current.reload())
    await waitFor(() => expect(result.current.newest.isError).toBe(true))
    expect(hours(result.current.bars)).toEqual(range(1990, 2002))
    market.isUp = true
    await shows(1990, 2001)
  })
})

describe('live updates of a filtered chart', () => {
  it.each([['causal', 2], ['zero_phase', 1000]] as const)('take what a new bar changes with a %s filter: %i bars', async (causality, limit) => {
    const { shows, sent } = openChart({ request: { denoise: { method: 'ema', causality } } })
    await shows(1990, 2000)
    const live = sentTo(sent, 'history').filter((params) => params.include_incomplete)
    expect(new Set(live.map((params) => params.limit))).toEqual(new Set([limit]))
  })
})
