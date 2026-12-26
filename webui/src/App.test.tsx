// @vitest-environment jsdom
import { focusManager } from '@tanstack/react-query'
import { act, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { answers } from './test/answers'
import { Failure, sentTo, type SentRequest } from './test/page'
import { CLOSED, LIVE, openWorkspace } from './test/workspace'

vi.mock('./components/OHLCChart')

afterEach(() => focusManager.setFocused(undefined))

describe('messages of the chart', () => {
  /** What stands on the chart besides the connection. */
  const messages = () => [...screen.queryAllByRole('alert'), ...screen.queryAllByRole('status')]
    .filter((box) => !box.hasAttribute('data-connection-kind')).map((box) => box.textContent)
  const refresh = () => act(() => { focusManager.setFocused(false); focusManager.setFocused(true) })

  it('are none in an open market', async () => {
    await openWorkspace()
    expect(messages()).toEqual([])
  })

  it('are one line in a closed market', async () => {
    await openWorkspace(CLOSED)
    await waitFor(() => expect(messages()).toHaveLength(1))
    expect(messages()[0]).toMatch(/^Market closed since \w+, 1[89] Dec 2026, \d\d:59\.$/)
  })

  it('are one line while nobody trades, which stays the same and can be put away', async () => {
    let seconds = 600
    const history = () => {
      seconds += 5
      return { ...answers.history, warnings: [{ code: 'data_stale', message: `The last quote is ${seconds} s old.` }] }
    }
    const { user, sent } = await openWorkspace({ history, tick: answers.tick_quiet })
    await waitFor(() => expect(messages()).toHaveLength(1))
    expect(messages()[0]).toMatch(/^No new quote since \w+, 2[23] Dec 2026, \d\d:50\.$/)
    await user.click(screen.getByRole('button', { name: 'Hide messages' }))
    const before = sentTo(sent, 'history').length
    refresh()
    await waitFor(() => expect(sentTo(sent, 'history').length).toBeGreaterThan(before + 1))
    await new Promise((resolve) => setTimeout(resolve, 50))
    expect(messages()).toEqual([])
  })

  it('say that Live is off, because the browser remembers that', async () => {
    const { user, press, sent } = await openWorkspace()
    await press('Lines')
    await user.click(screen.getByRole('checkbox', { name: 'Live' }))
    await user.keyboard('{Escape}')
    expect(messages()).toEqual(['Live is off, so the chart does not move. You can switch it on under Lines.'])
    const before = sent.length
    refresh()
    await waitFor(() => expect(sent.length).toBeGreaterThan(before))
    const paths = sent.slice(before).filter((request) => request.params.include_incomplete !== false).map((request) => request.path)
    expect(paths.filter((path) => path === 'history' || path === 'tick')).toEqual([]) // neither the forming bar nor a quote
  })

  it('say that an update failed, and leave the chart as it is', async () => {
    let isUp = true
    const { bars } = await openWorkspace({
      history: (request: SentRequest) => (isUp ? LIVE(request) : new Failure(503, { success: false, error: 'MT5 terminal is not connected.' })),
    })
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
    const { user, toggleLevel } = await openWorkspace({ confluence: new Failure(404, { success: false, error: 'No price levels found.' }) })
    await toggleLevel('Confluence')
    await waitFor(() => expect(messages()).toEqual(['Confluence: No price levels found.']))
    await user.click(screen.getByRole('button', { name: 'Hide messages' }))
    expect(messages()).toEqual([])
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

describe('an answer that a panel cannot draw', () => {
  it('leaves the rest of the page usable', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => {}) // where React reports it
    const { press, bars } = await openWorkspace({ methods: { methods: [null] } })
    await press('Forecast')
    expect(await screen.findByText('The forecast panel cannot be shown.')).toBeTruthy()
    expect(bars()).toBe(121)
    await press('Watch')
    expect(screen.queryByText('The forecast panel cannot be shown.')).toBeNull()
    expect(screen.getByRole('dialog', { name: 'Watchlist radar' })).toBeTruthy()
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
