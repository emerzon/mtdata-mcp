// @vitest-environment jsdom
import { focusManager } from '@tanstack/react-query'
import { act, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { Failure, sentTo, type SentRequest } from './test/page'
import { CLOSED, LIVE, openWorkspace } from './test/workspace'

vi.mock('./components/OHLCChart')

afterEach(() => focusManager.setFocused(undefined))

describe('messages of the chart', () => {
  /** What stands on the chart besides the connection. */
  const messages = () => [...screen.queryAllByRole('alert'), ...screen.queryAllByRole('status')]
    .filter((box) => !box.hasAttribute('data-connection-kind')).map((box) => box.textContent)

  it('are none in an open market', async () => {
    await openWorkspace()
    expect(messages()).toEqual([])
  })

  it('are one line in a closed market', async () => {
    await openWorkspace(CLOSED)
    await waitFor(() => expect(messages()).toHaveLength(1))
    expect(messages()[0]).toMatch(/^Market closed since \w+, 1[89] Dec 2026, \d\d:59\.$/)
  })

  it('say that an update failed, and leave the chart as it is', async () => {
    let isUp = true
    const { bars } = await openWorkspace({
      history: (request: SentRequest) => (isUp ? LIVE(request) : new Failure(503, { success: false, error: 'MT5 terminal is not connected.' })),
    })
    const refresh = () => act(() => { focusManager.setFocused(false); focusManager.setFocused(true) })
    isUp = false
    refresh()
    await waitFor(() => expect(messages()).toHaveLength(1))
    expect(messages()[0]).toMatch(/^No update since .*\d\d:\d\d\. MT5 terminal is not connected\.$/)
    expect(bars()).toBe(121)
    expect(screen.queryByRole('button', { name: 'Reload chart' })).toBeNull()
    isUp = true
    refresh()
    await waitFor(() => expect(messages()).toEqual([]))
  })

  it('can be put away, and come back with something new', async () => {
    const { user } = await openWorkspace({ confluence: new Failure(404, { success: false, error: 'No price levels found.' }) })
    const toggle = async (name: string) => {
      await user.click(screen.getByRole('button', { name: 'Levels' }))
      await user.click(screen.getByRole('switch', { name }))
      await user.keyboard('{Escape}')
    }
    await toggle('Confluence')
    await waitFor(() => expect(messages()).toEqual(['Confluence: No price levels found.']))
    await user.click(screen.getByRole('button', { name: 'Hide messages' }))
    expect(messages()).toEqual([])
  })
})

describe('settings of support and resistance', () => {
  async function openLevels() {
    const page = await openWorkspace()
    await page.user.click(screen.getByRole('button', { name: 'Levels' }))
    await page.user.click(screen.getByRole('switch', { name: 'Support / Resistance' }))
    await waitFor(() => expect(page.priceLines()).not.toEqual([]))
    return { ...page, requests: () => sentTo(page.sent, 'support-resistance') }
  }

  it('leaves the choice to the server, and says which tolerance it took', async () => {
    const { requests } = await openLevels()
    expect(requests()).toEqual([{ symbol: 'EURUSD', timeframe: 'H1' }])
    expect(screen.getByText(/^Touches within 0\.\d+ form one level \(0\.5 x ATR\(14\) of H1\)\.$/)).toBeTruthy()
  })

  it('asks once for a lookback that is typed key by key', async () => {
    const { requests, user } = await openLevels()
    await user.type(screen.getByLabelText('Lookback (bars)'), '1500{Enter}')
    await waitFor(() => expect(requests().slice(1)).toEqual([{ symbol: 'EURUSD', timeframe: 'H1', lookback: 1500 }]))
    await user.clear(screen.getByLabelText('Lookback (bars)'))
    await user.type(screen.getByLabelText('Lookback (bars)'), '50{Enter}')
    expect(screen.getByText('At least 100.')).toBeTruthy()
    await user.click(screen.getByLabelText('Min touches'))
    expect(requests()).toHaveLength(2)
  })
})

describe('menus and panels', () => {
  const isOpen = (name: string) => screen.queryByRole('dialog', { name }) !== null

  it('close with a second click, and with a click on the chart that does nothing else', async () => {
    const { user } = await openWorkspace()
    for (const name of ['Symbol', 'Levels', 'Lines', 'Indicators', 'Auth']) {
      const button = name === 'Symbol' ? screen.getByText('EURUSD').closest('button')! : screen.getByRole('button', { name })
      await user.click(button)
      expect(isOpen(name)).toBe(true)
      // Nothing outside the menu gets this click, neither its button nor the chart.
      expect(document.body.style.pointerEvents).toBe('none')
      await user.pointer({ target: document.documentElement, keys: '[MouseLeft]' })
      expect(isOpen(name)).toBe(false)
    }
  })

  it('take the focus, and close with Escape one after the other', async () => {
    const { user } = await openWorkspace()
    await user.click(screen.getByRole('button', { name: 'Forecast' }))
    const panel = screen.getByRole('dialog', { name: 'Forecast panel' })
    expect(panel.contains(document.activeElement)).toBe(true)
    await user.click(screen.getByRole('button', { name: 'Lines' }))
    await user.keyboard('{Escape}')
    expect([isOpen('Lines'), isOpen('Forecast panel')]).toEqual([false, true])
    await user.keyboard('{Escape}')
    expect(isOpen('Forecast panel')).toBe(false)
    expect(document.activeElement).toBe(screen.getByRole('button', { name: 'Forecast' }))
  })

  it('leave the page beside a panel usable', async () => {
    const { user, sent } = await openWorkspace()
    await user.click(screen.getByRole('button', { name: 'Idea' }))
    await user.selectOptions(screen.getByLabelText('Timeframe'), 'D1')
    expect(isOpen('Trade idea panel')).toBe(true)
    await waitFor(() => expect(sentTo(sent, 'history').at(-1)?.timeframe).toBe('D1'))
  })
})

describe('symbol search', () => {
  async function openSearch(search: (text: unknown) => unknown) {
    const page = await openWorkspace({ instruments: ({ params }: SentRequest) => search(params.search) })
    await page.user.click(screen.getByText('EURUSD').closest('button')!)
    const field = screen.getByLabelText('Search instruments')
    expect(document.activeElement).toBe(field)
    return { ...page, field, searches: () => sentTo(page.sent, 'instruments').map((params) => params.search) }
  }

  it('waits for a pause in typing, and Enter takes the first hit', async () => {
    const { user, field, searches, sent } = await openSearch((text) => ({ items: [{ symbol: `${String(text).toUpperCase()}.x` }] }))
    await user.type(field, 'usdjpy{Enter}')
    await waitFor(() => expect(screen.getByText('USDJPY.x')).toBeTruthy())
    expect(searches()).toEqual(['usdjpy'])
    expect(sentTo(sent, 'history').at(-1)?.symbol).toBe('USDJPY.x')
  })

  it('keeps the hits while the next ones are read', async () => {
    const { user, field } = await openSearch((text) => (text === 'usd' ? { items: [{ symbol: 'USDJPY' }] } : new Promise(() => {})))
    await user.type(field, 'usd')
    await screen.findByText('USDJPY')
    await user.type(field, 'c')
    await new Promise((resolve) => setTimeout(resolve, 300))
    expect(screen.getByText('USDJPY')).toBeTruthy()
  })
})
