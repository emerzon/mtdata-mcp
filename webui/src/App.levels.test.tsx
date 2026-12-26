// @vitest-environment jsdom
import { focusManager } from '@tanstack/react-query'
import { act, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { saveJSON } from './lib/storage'
import { answers } from './test/answers'
import { Failure, sentTo, type SentRequest } from './test/page'
import { openWorkspace } from './test/workspace'

vi.mock('./components/OHLCChart')

afterEach(() => focusManager.setFocused(undefined))

const shift = (hours: number) => ({
  history: ({ params }: SentRequest) => {
    const answer = params.include_incomplete ? answers.history_live : answers.history
    return { ...answer, data: answer.data.map((bar) => ({ ...bar, time: bar.time + hours * 3600 })) }
  },
})

describe('settings of support and resistance', () => {
  async function openLevels(changes = {}) {
    const page = await openWorkspace(changes)
    await page.press('Levels')
    await page.user.click(screen.getByRole('switch', { name: 'Support / Resistance' }))
    return { ...page, requests: () => sentTo(page.sent, 'support-resistance') }
  }

  it('leaves the choice to the server, and says which tolerance it took', async () => {
    const { requests } = await openLevels()
    expect(await screen.findByText(/^Touches within 0\.\d+ form one level \(0\.5 x ATR\(14\) of H1\)\.$/)).toBeTruthy()
    expect(requests()).toEqual([{ symbol: 'EURUSD', timeframe: 'H1' }])
  })

  it('asks once for a lookback that is typed key by key', async () => {
    const { requests, fill, user } = await openLevels()
    await fill('Lookback (bars)', '1500{Enter}')
    await waitFor(() => expect(requests().slice(1)).toEqual([{ symbol: 'EURUSD', timeframe: 'H1', lookback: 1500 }]))
    await fill('Lookback (bars)', '50{Enter}')
    expect(screen.getByText('At least 100.')).toBeTruthy()
    await user.click(screen.getByLabelText('Min touches'))
    expect(requests()).toHaveLength(2)
  })

  it('asks for a change while the levels are loading, and after an empty answer', async () => {
    const { requests, fill } = await openLevels({
      'support-resistance': ({ params }: SentRequest) =>
        params.min_touches === 2 ? answers.support_resistance
          : params.min_touches ? new Failure(404, { success: false, error: 'No price levels found.' })
            : new Promise(() => {}),
    })
    await fill('Min touches', '9{Enter}')
    expect(await screen.findByText('Support/resistance: No price levels found.')).toBeTruthy()
    expect(screen.getByRole('switch', { name: 'Support / Resistance' }).getAttribute('aria-checked')).toBe('true')
    await fill('Min touches', '2{Enter}')
    await waitFor(() => expect(screen.queryByText(/No price levels found/)).toBeNull())
    expect(requests().map((request) => request.min_touches)).toEqual([undefined, 9, 2])
  })
})

describe('pivots', () => {
  it('come from the last day on a chart of hours, and say so', async () => {
    const { toggleLevel, priceLines, press, sent } = await openWorkspace()
    await toggleLevel('Pivots')
    await waitFor(() => expect(priceLines()).toContain('Day R1'))
    await press('Levels')
    expect(screen.getByText('From the day that began on Mon, 21 Dec 2026.')).toBeTruthy()
    expect(sentTo(sent, 'pivots')).toEqual([{ symbol: 'EURUSD', timeframe: 'D1', method: 'classic' }])
  })

  it('come from a longer period on longer charts, or from the one that the user chooses', async () => {
    const { toggleLevel, choose, press, sent } = await openWorkspace()
    const periods = () => sentTo(sent, 'pivots').map((request) => request.timeframe)
    await toggleLevel('Pivots')
    await choose('Timeframe', 'D1')
    await waitFor(() => expect(periods()).toEqual(['D1', 'W1']))
    await press('Levels')
    await choose('Period', 'MN1')
    await waitFor(() => expect(periods()).toEqual(['D1', 'W1', 'MN1']))
  })

  it('of one chart are never drawn on another one while its own are read', async () => {
    let answer = (_pivots: unknown) => {}
    const { toggleLevel, choose, priceLines } = await openWorkspace({
      pivots: ({ params }: SentRequest) =>
        (params.timeframe === 'D1' ? answers.pivots : new Promise((resolve) => { answer = resolve })),
    })
    await toggleLevel('Pivots')
    await waitFor(() => expect(priceLines()).toContain('Day R1'))
    await choose('Timeframe', 'D1')
    await waitFor(() => expect(priceLines()).toEqual([]))
    act(() => answer({ ...answers.pivots, timeframe: 'W1' }))
    await waitFor(() => expect(priceLines()).toContain('Week R1'))
  })

  it('are read again when a bar closes, and only then', async () => {
    let hours = 0
    const { toggleLevel, sent, priceLines, bars } = await openWorkspace({ history: (request: SentRequest) => shift(hours).history(request) })
    const refresh = () => act(() => { focusManager.setFocused(false); focusManager.setFocused(true) })
    await toggleLevel('Pivots')
    await waitFor(() => expect(priceLines()).toHaveLength(7))
    refresh()
    expect(sentTo(sent, 'pivots')).toHaveLength(1)
    hours = 1
    refresh()
    await waitFor(() => expect(bars()).toBe(122))
    await waitFor(() => expect(sentTo(sent, 'pivots')).toHaveLength(2))
    expect(priceLines()).toHaveLength(7)
  })
})

describe('the settings of the chart', () => {
  it('stay for another symbol and after a reload of the page', async () => {
    const first = await openWorkspace({ instruments: { items: [{ symbol: 'USDJPY' }] } })
    await first.toggleLevel('Pivots')
    await first.choose('Timezone', 'server')
    await first.press('Lines')
    await first.user.click(screen.getByRole('checkbox', { name: 'Bid' }))
    await first.user.keyboard('{Escape}')
    await first.press('EURUSD')
    await first.user.type(screen.getByLabelText('Search instruments'), 'usdjpy{Enter}')
    await waitFor(() => expect(sentTo(first.sent, 'pivots').at(-1)?.symbol).toBe('USDJPY'))
    await waitFor(() => expect(first.priceLines()).toEqual(expect.arrayContaining(['Day R1', 'Bid'])))
    await first.choose('Timeframe', 'D1')
    first.unmount()

    const second = await openWorkspace()
    expect(screen.getByLabelText<HTMLSelectElement>('Timeframe').value).toBe('D1')
    expect(screen.getByLabelText<HTMLSelectElement>('Timezone').value).toBe('server')
    await waitFor(() => expect(second.priceLines()).toEqual(expect.arrayContaining(['Bid'])))
    await waitFor(() => expect(sentTo(second.sent, 'pivots')).toHaveLength(1))
  })

  it('do nothing if the user chooses what is there already', async () => {
    saveJSON('recent_symbols', ['EURUSD'])
    const { choose, press, sent } = await openWorkspace()
    await press('click a candle')
    const before = sent.length
    await choose('Timeframe', 'H1')
    await press('EURUSD')
    await press('EURUSD Recent')
    expect(screen.getByRole('button', { name: 'Clear anchor' })).toBeTruthy()
    expect(sent.length).toBe(before)
  })
})
